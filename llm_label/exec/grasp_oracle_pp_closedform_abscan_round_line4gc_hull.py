#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4gc_hull.py — line4gc 的 hull 版（使用者 2026-11-22：hull 已過估，除桌子外不加安全距離；A／B／G 後退／預備點距離／MoveIt 都換 hull；「三場」）。★ 新檔。
＝grasp_oracle_pp_closedform_abscan_round_line4gc.py，換五處（其餘規則、候選、排序、E、G 判定〔gc〕、IK、放置位置規則不變）：
  形狀：每個物體＝nodeXX.ply 同一份體素（instances labels＋hull occupancy → on_rule_v5_solid.fill → 節點 label；斷言＝shapes.json 體素數／外框），
        依本次請求的 moved 平移（物體只會平移，grasp_oracle_g11.apply）；fcl 用其外表面網格，「頂點在內」用體素。
  1 A：全開夾爪 vs 目標＋支撐物＋其他物體（間距 0）＋桌子（TABLE_BOX＋R_CLEAR 5 mm），grasp_hull_ca.first_contact 自 S_BACK 往內 → d_c
       （S_BACK 就碰＝approach_start_collision；到 A_LOW 沒碰＝no_contact）
  2 B：first_free([全開夾爪 vs 同 A, 合爪凸塊 C0["all"] vs 支撐物＋其他物體＋桌子], d_c, S_BACK) → d_b（None＝close_backoff_exceeded）
  3 G 後退：E＋G（原 _E_G）先碰 → first_free([同 B 兩項, 非指墊凸塊 C0["non"] vs 目標], d_b, S_BACK) → d_g（None＝nonpad_backoff_exceeded）；
       在 d_g 重算 E＋G，仍先碰 → raise。line4 逐 1 mm 回掃（d_b＋1 mm 起到 d_g 前；跳過 A、B 兩項會碰的格）同原 line4。
  4 預備點／退出距離（d_pick2、d_place2）：同原各 body，對 hull（間距 0）＋桌子（TABLE_BOX＋R_ 3 cm，同原 solve_d 的桌子），
       夾著的物體＝目標 hull 網格（取代方塊）；first_free(…, APPROACH_D, D_FAR＝2.0 m)
  5 MoveIt：faithful_v5_hull.Server（場景物體＝網格、不放大；桌子 RRT 照舊 TABLE_PAD）
保守推進的已知偏差（closedform/verify_hull_ca.py、verify_hull_ca_free.py）：不會比精確解深；first_free 遇「近處有空隙、遠處又碰」會跳到最外側（偏淺）。
環境變數 HULL_EXACT＝1：每次幾何呼叫另用 grasp_hull_sweep 精確區間算 d_c／d_b／d_g 記到 r["hull_exact"]（只記錄，慢）。
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round_line4gc as BASE   # noqa: E402
import grasp_closedform_approach as CFA                         # noqa: E402
import grasp_oracle_g17h_lazy_mm2_sgw_fast_box as BOX           # noqa: E402
import grasp_oracle_g17c as O17c                                # noqa: E402
import faithful_v2 as F2                                        # noqa: E402
import faithful_v5_hull as F5H                                  # noqa: E402
import grasp_hull_ca as CA                                      # noqa: E402
import grasp_hull_sweep as HS                                   # noqa: E402

LA = BASE.LA
GLA, PD, Ff, S1, OFF = CFA.GLA, CFA.PD, CFA.Ff, CFA.S1, CFA.OFF
EXP = S1.REPO / "llm_label" / "experiments" / "task_design_20261115"
sys.path.insert(0, str(EXP))
import sg_pred_common_c4 as C4      # noqa: E402
import on_rule_v5_solid as S5       # noqa: E402

if LA.__name__ != "grasp_oracle_pp_lazyapproach" or O17c.F2 is not F2:
    raise RuntimeError("oracle 模組鏈不符")
EVAL = C4.EVAL
SH = EVAL / "llm_label_pp_shapes_c4"
D_FAR = 2.0
STEP = CFA.SCAN_STEP
_load0 = BOX.load_scene_pre
_SG, _SC, CUR = {}, {}, {}


# ── 場景與目前位置 ──
def load_pre_rec(sc):
    r = _load0(sc); _SG[id(r[0])] = sc
    return r


for _m in [m for m in list(sys.modules.values()) if m is not None and getattr(m, "load_scene", None) is _load0]:
    _m.load_scene = load_pre_rec
_apply0 = O17c.O11.apply


def apply_rec(sg, meshes, moved, on):
    if id(sg) not in _SG:
        raise RuntimeError("apply：不知道場景")
    CUR.update(scene=_SG[id(sg)], moved={int(k): np.asarray(v, float) for k, v in moved.items()})
    sg2, m2 = _apply0(sg, meshes, moved, on)
    CUR["m2"] = m2
    return sg2, m2


O17c.O11.apply = apply_rec


def shapes(sc):
    if sc in _SC:
        return _SC[sc]
    import json
    sh = json.loads((SH / sc / "shapes.json").read_text())
    ir = C4.INST_ROOTS[C4.scenes()[sc]]
    if sh["build_meta"]["inst_root"] != ir or sh["build_meta"]["hull_root"] != C4.HULL_ROOT or sh["build_meta"]["fill"] != "on_rule_v5_solid.fill":
        raise RuntimeError(f"{sc}: shapes.json 來源與 C4 不符")
    z = np.load(EVAL / ir / sc / "instances.npz"); h = np.load(EVAL / C4.HULL_ROOT / sc / "hull.npz")
    if not np.array_equal(z["grid_min"], h["grid_min"]):
        raise RuntimeError(f"{sc}: 網格與 hull 不符")
    solid = S5.fill(z["labels"], h["occupancy"].astype(bool))
    out = {}
    for n in sh["nodes"]:
        S = HS.Shape(solid == n["label"], z["grid_min"].astype(float), float(z["voxel_size"]), f"O{n['id']}")
        if S.n_vox != n["n_vox"] or np.abs(S.bounds - np.array([n["bbox_min"], n["bbox_max"]])).max() > 1e-4 + 1e-9:
            raise RuntimeError(f"{sc} node{n['id']}: 體素數或外框與 shapes.json 不符")
        out[n["id"]] = S
    _SC[sc] = out
    return out


def off(z, extra=None):
    o = CUR["moved"].get(int(z), np.zeros(3))
    return o if extra is None else o + np.asarray(extra, float)


def obs(zs, table=None, extra=None):
    """zs：物體 id；table＝r（None＝不含桌）；extra＝{id: 額外平移}（放置後的目標）。斷言體素形狀＋平移＝目前網格外框。"""
    shp = shapes(CUR["scene"]); extra = extra or {}
    ss, os_, ls = [], [], []
    for z in zs:
        S = shp[int(z)]; o = off(z, extra.get(int(z)))
        if int(z) not in extra and np.abs(S.bounds + o - np.asarray(CUR["m2"][int(z)].bounds, float)).max() > 1e-6:
            raise RuntimeError(f"O{z}: 體素形狀＋平移 ≠ 目前網格外框")
        ss.append(S); os_.append(o); ls.append(f"O{z}")
    ax, lo, hi = GLA.TABLE_BOX
    return CA.Obstacles(ss, None if table is None else (lo, hi, table), os_, ls)


def mesh_body(m, shift=None):
    V = np.asarray(m.vertices, float) + (0 if shift is None else np.asarray(shift, float))
    return PD.Body(V, np.asarray(m.faces, int), np.asarray(m.edges_unique, int), np.asarray(m.faces_unique_edges, int))


# ── 1–3：幾何 ──
def geometry_hull(S, H, x, present, supports, c, u, k, mesh, hull_obj, sl, C0, tm):
    ta = time.perf_counter()
    w = -np.asarray(u, float); oth = [z for z in present if z != x]
    T0 = S1.tcp_frame(c, u, k) @ H.Gr.X; Wb0 = T0 @ C0["relB"]
    hb = OFF.hand_body(T0, 0.0, Ff.GRIP_ALL); P = CFA._moved(C0["all"], Wb0)
    O_all, O_oth, O_tgt = obs([x] + oth, GLA.R_CLEAR), obs(oth, GLA.R_CLEAR), obs([x])
    tm["A_mode"] = tm["B_mode"] = "hull_ca"
    A = CA.first_contact(hb, w, O_all, CFA.S_BACK, CFA.A_LOW); tm["steps_A"] = A["it"]
    if A["d"] is None:
        return dict(gate="no_contact")
    if A["it"] == 0:
        return dict(gate="approach_start_collision", objs=[A["by"]])
    d_c, by_c = A["d"], A["by"]
    tm["t_A"] = time.perf_counter() - ta; tb = time.perf_counter()
    partsAB = [("hand_open", hb, O_all), ("pieces", P, O_oth)]
    B = CA.first_free(partsAB, w, d_c, CFA.S_BACK); tm["t_B"] = time.perf_counter() - tb; tm["steps_B"] = B["it"]
    base = dict(d_contact=d_c, contact_by=by_c)
    if B["d"] is None:
        return dict(base, gate="close_backoff_exceeded", objs=[B["by"]])
    d_b = B["d"]; base.update(d_backoff=d_b, backoff_by=B["by"])
    if os.environ.get("HULL_EXACT"):
        base["hull_exact"] = _exact(hb, P, CFA._moved(C0["non"], Wb0), w, x, oth)
    g, fq, first = CFA._E_G(H, c, w, u, k, d_b, mesh, hull_obj, sl, C0["relB"], tm, C0)
    if not (np.isfinite(fq[1]) and np.isfinite(fq[-1])):
        return dict(base, gate="no_contact_angle", d_final=d_b, g_steps=0, g_first_hit=None)
    if first is None:
        base.update(d_final=d_b, g_steps=0, g_first_hit=None, grasp_point=g, f_plus=fq[1], f_minus=fq[-1], q_c=min(fq[1], fq[-1]))
        return dict(base, gate=None, between_finger=None)
    # G 後退（§4 b 的 hull 版）
    tgb = time.perf_counter()
    NB = CFA._moved(C0["non"], Wb0)
    G = CA.first_free(partsAB + [("nonpad", NB, O_tgt)], w, d_b, CFA.S_BACK); tm["t_Gback"] = time.perf_counter() - tgb
    if G["d"] is None:
        r = dict(base, gate="nonpad_backoff_exceeded", g_steps=1, g_first_hit=first)
    else:
        d = G["d"]
        g2, fq2, again = CFA._E_G(H, c, w, u, k, d, mesh, hull_obj, sl, C0["relB"], tm, C0)
        if again is not None and np.isfinite(fq2[1]) and np.isfinite(fq2[-1]):
            raise RuntimeError(f"G 後退後仍先碰：{again}（d_g 處非指墊不碰目標 hull 的構造不成立）")
        if not (np.isfinite(fq2[1]) and np.isfinite(fq2[-1])):
            r = dict(base, gate="no_contact_angle", d_final=d, g_steps=1, g_first_hit=first)
        else:
            r = dict(base, d_final=d, g_steps=1, g_first_hit=first, grasp_point=g2, f_plus=fq2[1], f_minus=fq2[-1], q_c=min(fq2[1], fq2[-1]),
                     gate=None, between_finger=None)
    # line4：d_b＋1 mm 起逐 1 mm（跳過 A、B 會碰的格），第一個 E＋G 合格即停；上限 d_g（不存在則 S_BACK）
    t0 = time.perf_counter(); d_g = r.get("d_final")
    hi = d_g - 1e-12 if (d_g is not None and r.get("gate") != "nonpad_backoff_exceeded") else CFA.S_BACK
    d, n, hit = d_b + STEP, 0, None
    Ms = [(CA._Moving(b), o) for _, b, o in partsAB]
    while d < hi:
        if all(CA.free_at(None, w, o, d, M)[0] for M, o in Ms):
            n += 1; tmx = {}
            g3, fq3, f3 = CFA._E_G(H, c, w, u, k, d, mesh, hull_obj, sl, C0["relB"], tmx, C0)
            if np.isfinite(fq3[1]) and np.isfinite(fq3[-1]) and f3 is None:
                hit = (d, g3, fq3); break
        d += STEP
    tm["t_Gscan"] = time.perf_counter() - t0; tm["n_Gscan"] = n; tm["d_g_b"] = d_g
    r["timing_line4"] = dict(t_Gscan=round(tm["t_Gscan"], 4), n_Gscan=n, d_g_b=d_g)
    if hit is None:
        return r
    d, g3, fq3 = hit
    keep = {k_: r[k_] for k_ in ("d_contact", "contact_by", "d_backoff", "backoff_by", "hull_exact") if k_ in r}
    return dict(keep, d_final=d, g_steps=1, g_first_hit=first, grasp_point=g3, f_plus=fq3[1], f_minus=fq3[-1],
                q_c=min(fq3[1], fq3[-1]), gate=None, between_finger=None, g_backoff="scan", d_g_b=d_g, timing_line4=r["timing_line4"])


def _exact(hb, P, NB, w, x, oth):
    shp = shapes(CUR["scene"]); tab = [("table", GLA.TABLE_BOX, GLA.R_CLEAR)]

    def f(body, zs, table=True):
        I = []
        for z in zs:
            Sz = shp[int(z)]; o = off(z)
            I.append(HS.intervals(PD.Body(body.V - o, body.F, body.Eu, body.FE), w, Sz))   # 形狀平移 o ＝ 剛體反向平移 o
        if table:
            I.append(GLA._I(body, w, tab)[0])
        return np.concatenate(I)
    t0 = time.perf_counter()
    Io = f(hb, [x] + oth); gA, d_c, _, _ = CFA._A_exact(Io, ["?"] * len(Io))
    out = dict(gate_A=gA, d_c=d_c)
    if gA is None:
        Iall = np.concatenate([Io, f(P, oth)]); d_b, _ = PD.min_clear(Iall, d_c)
        d_g = None if d_b is None else PD.min_clear(np.concatenate([Iall, f(NB, [x], False)]), d_b)[0]
        out.update(d_b=d_b, d_g=d_g)
    out["t"] = round(time.perf_counter() - t0, 3)
    return out


CFA._geometry_cf = geometry_hull
if CFA.geometry_cf.__globals__["_geometry_cf"] is not geometry_hull:
    raise RuntimeError("替換失敗")


# ── 4：預備點／退出距離 ──
def _solve_hull(parts, u):
    r = CA.first_free(parts, -np.asarray(u, float), LA.B.APPROACH_D, D_FAR)
    return r["d"], ("min" if r["by"] is None else r["by"])


def d_pick_hull(S, x, g, u, k, fc, present):
    T0 = S1.tcp_frame(g, u, k) @ OFF._ST["Gr"].X
    oth = [z for z in present if z != x]
    Oa, Oo = obs(present, OFF.R_), obs(oth, OFF.R_)
    held = mesh_body(CUR["m2"][int(x)])
    return _solve_hull([("hand_static", OFF.hand_body(T0, 0.0, OFF.STAT), Oa), ("hand_open", OFF.hand_body(T0, 0.0, OFF.MOVE), Oa),
                        ("hand_closed_qc", OFF.hand_body(T0, fc, OFF.MOVE), Oo), ("hand_closed_max", OFF.hand_body(T0, LA.FMAX, OFF.MOVE), Oo),
                        ("held", held, Oo)], u)


def d_place_hull(S, x, T0, u, fc, present, dd):
    oth = [z for z in present if z != x]
    Oo = obs(oth, OFF.R_); Op = Oo + obs([x], None, {int(x): dd})
    held = mesh_body(CUR["m2"][int(x)], dd)
    return _solve_hull([("hand_static", OFF.hand_body(T0, 0.0, OFF.STAT), Op), ("hand_closed_qc", OFF.hand_body(T0, fc, OFF.MOVE), Oo),
                        ("hand_closed_max", OFF.hand_body(T0, LA.FMAX, OFF.MOVE), Oo), ("held", held, Oo),
                        ("hand_open", OFF.hand_body(T0, 0.0, OFF.MOVE), Op)], u)


LA.d_pick2, LA.d_place2 = d_pick_hull, d_place_hull

# ── 5：MoveIt ──
F2.Server = F5H.Server

if __name__ == "__main__":
    sys.stdin = LA.OFF._Stdin(sys.stdin)
    LA.OFF.O17c.main()
