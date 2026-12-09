#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_lazy_approach.py — P-P 夾取：舊 lazy 候選＋推到接觸（規格 llm_label/experiments/task_design_20261115/SPEC_grasp_lazy_approach.md，
使用者 2026-11-20「好」）。★ 新檔；grasp_approach.py、grasp_g17h_lazy.py、grasp_g17f.py、round_official 皆不改。

§1 候選與順序（沿用 grasp_g17h_lazy）：grasp_gen.candidates（OBB 兩軸 × θ 90/75/60/45 × h±，寬 > MAX_W 跳過）× k＝±a；
   θ 由大到小一組一組算，組內 (−面積, 候選序, −sign)，有一個成功就停。TCP 在通過質心 c（sg centroid_m）、方向 u 的直線上。
§2 每個候選（取代 plan_pose s0 面積規則與 pose_f 固定點、四個關卡）：
   A 全開推到接觸、B 合爪 0→0.7 後退：grasp_approach.geometry 同算法，只把支撐物、桌子的 r 由 0 改為 TABLE_CLEAR（5 mm，舊規則）。
   E 兩側接觸角 f₊、f₋：各側指墊模擬合爪（每 0.005 rad，碰 hull 後二分到 5e-4，取未碰端；2026-11-20 取代不收斂的固定點），q_c＝min。
   G 指墊先碰（hull 上）：不動部位在 g、k 正側手指非指墊 link 在 0→f₊、負側在 0→f₋ 對 hull（fcl）；碰到 → 退 G_STEP 並跳過 B 碰撞區間，重算 E、G。
   D 兩指之間（G 定案深度）：指墊 0→0.7 任一格碰 hull。
   F 面積（排序）：pad_poly(u, w, h0, off_u, 0) ∩ bbox 截面，off_u＝q_c 時兩指墊中點相對 c 沿 u。
§3 IK、arm_free、Ff.path_f（入口檔換成兩角度版 path_f2），close_finger＝q_c、close_finger_max＝0.7。
除錯輸出（不影響結果）：GRASP_LOG＝目錄 → 每次呼叫一個 json；GRASP_DUMP＝目錄 → 選中夾法 npz（夾爪 q_c／0.7、方塊、hull）。
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                                   # noqa: E402
import grasp_g17 as G17                                # noqa: E402
import grasp_g17e as E                                 # noqa: E402
import grasp_g17f as Ff                                # noqa: E402
import grasp_oracle_g17h_lazy_mm2_sgw_fast_round_official as OFF   # noqa: E402
import prep_d_round as PD                              # noqa: E402
import stage1b_cartesian as B                          # noqa: E402

C, S1, GG = G17.C, G17.S1, G17.GG
S_BACK, FMAX = Ff.S_BACK, F.FINGER_MAX
R_ = OFF.R_                                            # 其他物體 3 cm
R_CLEAR = GG.TABLE_CLEAR                               # 支撐物、桌子 5 mm（舊 pose_f ③）
G_STEP = 5e-4                                          # G 後退間隔（舊 plan_pose 深度掃描間隔）
TABLE_C = np.asarray(C.BASE, float) + np.array([0.0, 0.0, -0.05])
TABLE_BOX = (np.eye(3), TABLE_C - np.array([1.5, 1.5, 0.05]), TABLE_C + np.array([1.5, 1.5, 0.05]))
FGRID = Ff.fgrid_f(FMAX)
HAND_MOV = [n for n in Ff.HAND if n not in Ff.STATIC]
if abs(FMAX - 0.7) > 1e-12 or len(FGRID) != 141 or abs(R_CLEAR - 0.005) > 1e-12 or abs(R_ - 0.03) > 1e-12:
    raise RuntimeError("常數與規格不符")


def side_links(pf):
    """k 正側／負側手指的非指墊會動 link（依 PadFaces 判定的指墊名稱前綴）。"""
    pre = {1: pf.name_plus.split("_")[0] + "_", -1: pf.name_minus.split("_")[0] + "_"}
    out = {s: [n for n in HAND_MOV if n.startswith(p)] for s, p in pre.items()}
    if sorted(out[1] + out[-1]) != sorted(HAND_MOV) or set(out[1]) & set(out[-1]):
        raise RuntimeError(f"左右手指 link 分組錯誤：{out}")
    return out


def contact_angles(H, g, u, k, hull_obj):
    """E（2026-11-20 改，使用者「改」；原固定點在 occb3_scene0003 兩值振盪不收斂）：模擬合爪。
    各側指墊（PadFaces 判定 k 正／負側）從 0 每 F_STEP 合，fcl 對 hull 第一次碰到 → 在前一格與該格間二分到 CONV_TOL_F，
    取「未碰」端為該側接觸角（偏張開＝側面保守）。依據 GraspIt! Hand::autoGrasp 逐步合爪＋jumpDOFToContact 細找。
    合到 0.7 都沒碰 → no_contact_angle；0 就碰（A 保證全開不入目標物方塊，不應發生）→ raise。回 (gate, {+1: f₊, −1: f₋})。"""
    pads = {1: H.pf.name_plus, -1: H.pf.name_minus}
    hit = lambda side, f: Ff.hit(H.geoms, [pads[side]], H.world(g, u, k, f), hull_obj) is not None
    out = {}
    for side in (1, -1):
        if hit(side, 0.0):
            raise RuntimeError(f"指墊 {pads[side]} 全開就碰到 hull")
        lo, hi = 0.0, None
        for f in FGRID[1:]:
            if hit(side, f):
                hi = f; break
            lo = f
        if hi is None:
            return "no_contact_angle", None
        while hi - lo > Ff.CONV_TOL_F:
            m = (lo + hi) / 2
            lo, hi = (lo, m) if hit(side, m) else (m, hi)
        out[side] = lo
    return None, out


def nonpad_hit(H, g, u, k, fs, sl, hull_obj):
    """G：不動部位在 g；各側手指非指墊 link 在 0→該側接觸角；回 (link, f) 或 None。"""
    n = Ff.hit(H.geoms, Ff.STATIC, H.world(g, u, k, 0.0), hull_obj)
    if n:
        return n, 0.0
    for side in (1, -1):
        for f in Ff.fgrid_f(fs[side]):
            n = Ff.hit(H.geoms, sl[side], H.world(g, u, k, f), hull_obj)
            if n:
                return n, f
    return None


def _I(body, w, labeled_boxes):
    I, lab = [], []
    for l, bx, r in labeled_boxes:
        x = PD.intervals(body, w, [bx], r); I.append(x); lab += [l] * len(x)
    return (np.concatenate(I) if I else np.zeros((0, 2))), lab


def geometry(S, H, x, present, supports, c, u, k, mesh, hull_obj, sl):
    """§2 A/B/E/G/D。回 dict(gate=None|關卡, ...)。"""
    oid = f"O{x}"; w = -np.asarray(u, float)
    T0 = S1.tcp_frame(c, u, k) @ H.Gr.X
    tgt = [(oid, OFF.box_w(S, oid), 0.0)]
    sup = [(f"O{z}", OFF.box_w(S, f"O{z}"), R_CLEAR) for z in supports]
    oth = [(f"O{z}", OFF.box_w(S, f"O{z}"), R_) for z in present if z != x and z not in supports]
    tab = [("table", TABLE_BOX, R_CLEAR)]
    # A
    Io, lo_ = _I(OFF.hand_body(T0, 0.0, Ff.GRIP_ALL), w, tgt + sup + oth + tab)
    if len(Io) and ((Io[:, 0] < S_BACK) & (S_BACK < Io[:, 1])).any():
        return dict(gate="approach_start_collision", objs=sorted({lo_[i] for i in np.where((Io[:, 0] < S_BACK) & (S_BACK < Io[:, 1]))[0]}))
    cand = np.where(Io[:, 1] <= S_BACK)[0] if len(Io) else np.zeros(0, int)
    if not len(cand):
        return dict(gate="no_contact")
    j = cand[np.argmax(Io[cand, 1])]
    d_c, by_c = float(Io[j, 1]) + PD.EPS_D, lo_[j]
    # B
    Ic, lc = [Io], list(lo_)
    for f in FGRID:
        x_, l_ = _I(OFF.hand_body(T0, f, OFF.MOVE), w, sup + oth + tab); Ic.append(x_); lc += l_
    Iall = np.concatenate(Ic)
    d_b, who = PD.min_clear(Iall, d_c)
    base = dict(d_contact=d_c, contact_by=by_c)
    if d_b is None or d_b > S_BACK:
        return dict(base, gate="close_backoff_exceeded", objs=[] if who is None else [lc[who]])
    base.update(d_backoff=d_b, backoff_by=None if who is None else lc[who])
    # E＋G
    d, n_g, first_hit = d_b, 0, None
    while True:
        g = np.asarray(c, float) + d * w
        err, fs = contact_angles(H, g, u, k, hull_obj)
        if err:
            return dict(base, gate=err, d_final=d, g_steps=n_g, g_first_hit=first_hit)
        h = nonpad_hit(H, g, u, k, fs, sl, hull_obj)
        if h is None:
            break
        first_hit = first_hit or [h[0], round(h[1], 4)]
        d, _ = PD.min_clear(Iall, d + G_STEP); n_g += 1
        if d is None or d > S_BACK:
            return dict(base, gate="nonpad_backoff_exceeded", g_steps=n_g, g_first_hit=first_hit)
    base.update(d_final=d, g_steps=n_g, g_first_hit=first_hit, grasp_point=g, f_plus=fs[1], f_minus=fs[-1], q_c=min(fs[1], fs[-1]))
    # D
    hit_f = None
    for f in FGRID:
        if Ff.hit(H.geoms, Ff.PADS, H.world(g, u, k, f), hull_obj):
            hit_f = f; break
    if hit_f is None:
        r = dict(base, gate="empty_between_fingers")
        if by_c.startswith("O") and by_c != oid and by_c not in {s[0] for s in sup}:
            r["objs"] = [by_c]
        return r
    return dict(base, gate=None, between_finger=hit_f)


def area_at(H, bb, c, u, a, g, qc):
    """F：舊 plan_pose 面積（pad_poly ∩ bbox 截面），指墊中點取 q_c 時；指墊中點須在參考直線上（偏離 > 1 mm raise）。"""
    P = H.Gr.pads_world(g, u, a, qc)
    mid = (P[0][:3, 3] + P[1][:3, 3]) / 2
    off_u = float((mid - c) @ u)
    dev = float(np.linalg.norm(mid - c - off_u * u))
    if dev > 1e-3:
        raise RuntimeError(f"指墊中點偏離參考直線 {dev * 1000:.2f} mm")
    w = np.cross(u, a); w /= np.linalg.norm(w)
    h0, rect = bb.section(c, a)
    return float(E.pad_poly(u, w, h0, off_u, 0.0).intersection(rect).area)


def _dump(path, H, chosen, S, x, present, mesh):
    import trimesh
    g, u, k = (np.asarray(chosen[q], float) for q in ("grasp_point", "u", "k"))
    D = {}
    for tag, f in (("grip_qc", chosen["close_finger"]), ("grip_f0.7", FMAX)):
        W = H.world(g, u, k, f)
        for n in Ff.GRIP_ALL:
            _, To, m = H.geoms[n]; T = W[n] @ To
            D[f"{tag}|{n}"] = (m.vertices @ T[:3, :3].T + T[:3, 3])[m.faces].reshape(-1, 3)
    for z in present:
        ax, lo, hi = OFF.box_w(S, f"O{z}")
        bm = trimesh.creation.box(hi - lo); Tb = np.eye(4); Tb[:3, :3] = ax.T; Tb[:3, 3] = ax.T @ ((lo + hi) / 2); bm.apply_transform(Tb)
        D[f"box|O{z}"] = bm.vertices[bm.faces].reshape(-1, 3)
    D[f"hull|O{x}"] = mesh.vertices[mesh.faces].reshape(-1, 3)
    np.savez(path, **{k_: v.astype(np.float32) for k_, v in D.items()})


def _js(o):
    if isinstance(o, dict):
        return {k: _js(v) for k, v in o.items() if k not in ("traj",)}
    if isinstance(o, (list, tuple)):
        return [_js(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def grasp_lazy_approach(S, Gr, x, present, sg, meshes, objs_all, q0):
    oid = f"O{x}"
    G17.setup(S, present, objs_all)
    T = dict(plan_joint=[], cartesian=[]); n0 = S.n_checks; t0 = time.perf_counter()
    H = Ff.hand(S, Gr); sl = side_links(H.pf)
    supports = [z for z in present if sg["on"][x][z]]
    c = np.array(sg["nodes"][x]["centroid_m"], float); mesh = meshes[x]; hull_obj = Ff.mesh_obj(mesh)
    cands, _ = GG.candidates(mesh, c)
    bb = E.BBox(mesh)
    scene_all = [("table", Ff.table_obj())] + [(f"O{z}", Ff.mesh_obj(meshes[z])) for z in present if z != x] + [(oid, hull_obj)]
    rows = [dict(i=i, axis=cd["axis"], skipped=cd["skipped"], width=cd["width"]) for i, cd in enumerate(cands) if "skipped" in cd]
    thetas = sorted({cd["theta"] for cd in cands if "skipped" not in cd}, reverse=True)
    chosen, done, t_geo = None, set(), 0.0
    try:
        for th in thetas:
            good = []
            for i, cd in enumerate(cands):
                if "skipped" in cd or cd["theta"] != th:
                    continue
                u, a = np.asarray(cd["u"], float), np.asarray(cd["a"], float)
                for sgn in (1, -1):
                    k = sgn * a
                    tg = time.perf_counter()
                    r = geometry(S, H, x, present, supports, c, u, k, mesh, hull_obj, sl)
                    if r["gate"] is None:
                        r["area"] = area_at(H, bb, c, u, a, r["grasp_point"], r["q_c"])
                    t_geo += time.perf_counter() - tg
                    meta = dict(i=i, axis=cd["axis"], theta=th, h_sign=cd["h_sign"], sign=sgn)
                    if r["gate"] is not None:
                        gate_a = "collision" if (r["gate"] == "empty_between_fingers" and r.get("objs")) else r["gate"]
                        a_ = {k_: r[k_] for k_ in ("objs",) if k_ in r}
                        rows.append(dict(meta, ok=False, gate="failed", geo=r["gate"], geo_info=_js(r), attempts=[dict(gate=gate_a, **a_)]))
                    else:
                        good.append((meta, r, u, k))
            done.add(th)
            good.sort(key=lambda t: (-t[1]["area"], t[0]["i"], -t[0]["sign"]))
            for gi, (meta, r, u, k) in enumerate(good):
                g = r["grasp_point"]; p_pre = g - B.APPROACH_D * u
                sols = C.ik_all(S1.tcp_frame(g, u, k), q0)
                if not sols:
                    rows.append(dict(meta, ok=False, gate="no_ik", geo_info=_js(r), attempts=[])); continue
                att = []
                for q_g in sols:
                    objs = Ff.arm_free(S, H.geoms, q_g, [0.0, FMAX], scene_all)
                    if objs:
                        att.append(dict(gate="collision", objs=objs)); continue
                    ok, rec = Ff.path_f(S, x, oid, g, p_pre, u, k, c, q_g, q0, r["q_c"], supports, objs_all, T)
                    att.append({k_: v for k_, v in rec.items() if k_ != "traj"})
                    if ok:
                        chosen = dict(grasp_point=g.tolist(), prep=p_pre.tolist(), u=u.tolist(), k=k.tolist(),
                                      close_finger=r["q_c"], close_finger_max=FMAX, f_plus=r["f_plus"], f_minus=r["f_minus"],
                                      q_grasp=rec["q_grasp"], q_end=rec["q_end"], traj=rec["traj"], moveit_check=rec["moveit_check"],
                                      axis=meta["axis"], theta=meta["theta"], h_sign=meta["h_sign"], sign=meta["sign"], area=r["area"],
                                      d_contact=r["d_contact"], contact_by=r["contact_by"], d_backoff=r["d_backoff"], backoff_by=r["backoff_by"],
                                      d_final=r["d_final"], g_steps=r["g_steps"], g_first_hit=r["g_first_hit"],
                                      between_finger=r["between_finger"], depth_fk=rec["depth_fk"])
                        break
                rows.append(dict(meta, ok=chosen is not None, gate="ok" if chosen else "failed", geo_info=_js(r), attempts=_js(att)))
                if chosen:
                    rows += [dict(m2, ok=False, gate="not_computed", attempts=[]) for m2, *_ in good[gi + 1:]]
                    break
            if chosen:
                break
    finally:
        S.clear()
    rows += [dict(i=i, axis=cd["axis"], theta=cd["theta"], h_sign=cd["h_sign"], sign=None, ok=False, gate="not_computed", attempts=[])
             for i, cd in enumerate(cands) if "skipped" not in cd and cd["theta"] not in done]
    res = dict(graspable=chosen is not None, chosen=chosen, supports=supports, candidates=rows,
               summary=None if chosen else G17.summarize(rows), n_checks=S.n_checks - n0, t_geometry=round(t_geo, 3),
               t_plan_joint=T["plan_joint"], t_cartesian=T["cartesian"], t_total=round(time.perf_counter() - t0, 3))
    stamp = int(time.time() * 1000)
    if os.environ.get("GRASP_LOG"):
        Path(os.environ["GRASP_LOG"], f"pick_O{x}_{stamp}.json").write_text(json.dumps(_js(dict(res, x=x, present=present)), ensure_ascii=False))
    if chosen and os.environ.get("GRASP_DUMP"):
        G17.setup(S, present, objs_all)
        try:
            _dump(Path(os.environ["GRASP_DUMP"]) / f"grasp_O{x}_{stamp}.npz", H, chosen, S, x, present, mesh)
        finally:
            S.clear()
    return res
