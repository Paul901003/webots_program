"""grasp_lazy_seq.py — 夾取候選照固定順序、通過就停，不算面積（SPEC_grasp_seq_no_area.md；使用者 2026-11-23「拿掉面積排序」「好」）。★ 新檔；舊檔不改。
grasp_lazy_seq＝grasp_lazy_approach.grasp_lazy_approach 複本，只改候選迴圈：
  原：同一 θ 全部候選先算幾何 → 依 (−面積, i, −sign) 排序 → 依序 IK／路徑，成功即停。
  新：候選依 (θ 由大到小, i, sign＋1 先) 逐個：幾何 → 過了 IK → arm_free → 路徑 → 成功即停；後面的候選記 not_computed。
  幾何呼叫 GLA.geometry（呼叫時查，保留三角形凸塊版等替換）。chosen.area 記 None。紀錄格式（rows、GRASP_LOG、GRASP_DUMP）同原函式。
patch()：box 版 OB._grasp0＝grasp_oracle_pp_closedform.grasp_timed（計時記錄）→ 把它呼叫的 _g0 換成 grasp_lazy_seq，並斷言。
"""
import json
import os
import time
from pathlib import Path

import numpy as np

import grasp_lazy_approach as GLA

G17, Ff, GG, E, C, S1, B = GLA.G17, GLA.Ff, GLA.GG, GLA.E, GLA.C, GLA.S1, GLA.B
FMAX = GLA.FMAX


def grasp_lazy_seq(S, Gr, x, present, sg, meshes, objs_all, q0):
    oid = f"O{x}"
    G17.setup(S, present, objs_all)
    T = dict(plan_joint=[], cartesian=[]); n0 = S.n_checks; t0 = time.perf_counter()
    H = Ff.hand(S, Gr); sl = GLA.side_links(H.pf)
    supports = [z for z in present if sg["on"][x][z]]
    c = np.array(sg["nodes"][x]["centroid_m"], float); mesh = meshes[x]; hull_obj = Ff.mesh_obj(mesh)
    cands, _ = GG.candidates(mesh, c)
    scene_all = [("table", Ff.table_obj())] + [(f"O{z}", Ff.mesh_obj(meshes[z])) for z in present if z != x] + [(oid, hull_obj)]
    rows = [dict(i=i, axis=cd["axis"], skipped=cd["skipped"], width=cd["width"]) for i, cd in enumerate(cands) if "skipped" in cd]
    order = sorted(((i, sgn) for i, cd in enumerate(cands) if "skipped" not in cd for sgn in (1, -1)),
                   key=lambda t: (-cands[t[0]]["theta"], t[0], -t[1]))
    chosen, t_geo, done = None, 0.0, 0
    try:
        for oi, (i, sgn) in enumerate(order):
            cd = cands[i]; done = oi + 1
            u, a = np.asarray(cd["u"], float), np.asarray(cd["a"], float); k = sgn * a
            meta = dict(i=i, axis=cd["axis"], theta=cd["theta"], h_sign=cd["h_sign"], sign=sgn)
            tg = time.perf_counter()
            r = GLA.geometry(S, H, x, present, supports, c, u, k, mesh, hull_obj, sl)
            t_geo += time.perf_counter() - tg
            if r["gate"] is not None:
                gate_a = "collision" if (r["gate"] == "empty_between_fingers" and r.get("objs")) else r["gate"]
                a_ = {k_: r[k_] for k_ in ("objs",) if k_ in r}
                rows.append(dict(meta, ok=False, gate="failed", geo=r["gate"], geo_info=GLA._js(r), attempts=[dict(gate=gate_a, **a_)])); continue
            g = r["grasp_point"]; p_pre = g - B.APPROACH_D * u
            sols = C.ik_all(S1.tcp_frame(g, u, k), q0)
            if not sols:
                rows.append(dict(meta, ok=False, gate="no_ik", geo_info=GLA._js(r), attempts=[])); continue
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
                                  axis=meta["axis"], theta=meta["theta"], h_sign=meta["h_sign"], sign=meta["sign"], area=None,
                                  d_contact=r["d_contact"], contact_by=r["contact_by"], d_backoff=r["d_backoff"], backoff_by=r["backoff_by"],
                                  d_final=r["d_final"], g_steps=r["g_steps"], g_first_hit=r["g_first_hit"],
                                  between_finger=r["between_finger"], depth_fk=rec["depth_fk"], order_pos=oi)
                    break
            rows.append(dict(meta, ok=chosen is not None, gate="ok" if chosen else "failed", geo_info=GLA._js(r), attempts=GLA._js(att)))
            if chosen:
                break
    finally:
        S.clear()
    rows += [dict(i=i, axis=cands[i]["axis"], theta=cands[i]["theta"], h_sign=cands[i]["h_sign"], sign=sgn, ok=False, gate="not_computed", attempts=[])
             for i, sgn in order[done:]]
    res = dict(graspable=chosen is not None, chosen=chosen, supports=supports, candidates=rows,
               summary=None if chosen else G17.summarize(rows), n_checks=S.n_checks - n0, t_geometry=round(t_geo, 3),
               t_plan_joint=T["plan_joint"], t_cartesian=T["cartesian"], t_total=round(time.perf_counter() - t0, 3), order="seq_no_area")
    stamp = int(time.time() * 1000)
    if os.environ.get("GRASP_LOG"):
        Path(os.environ["GRASP_LOG"], f"pick_O{x}_{stamp}.json").write_text(json.dumps(GLA._js(dict(res, x=x, present=present)), ensure_ascii=False))
    if chosen and os.environ.get("GRASP_DUMP"):
        G17.setup(S, present, objs_all)
        try:
            GLA._dump(Path(os.environ["GRASP_DUMP"]) / f"grasp_O{x}_{stamp}.npz", H, chosen, S, x, present, mesh)
        finally:
            S.clear()
    return res


def patch():
    """box 版 OB._grasp0＝grasp_oracle_pp_closedform.grasp_timed（只寫 timing_O 記錄），它呼叫模組變數 _g0＝GLA.grasp_lazy_approach
    → 換 _g0（保留計時記錄）。（2026-11-23 寫成後、未用於任何結果前改：原寫法斷言 OB._grasp0 is GLA.grasp_lazy_approach，import 測試時 raise。）"""
    import grasp_oracle_g17h_lazy_mm2_sgw_fast_box as OB
    import grasp_oracle_pp_closedform as PCF
    if OB._grasp0 is not PCF.grasp_timed or PCF._g0 is not GLA.grasp_lazy_approach:
        raise RuntimeError(f"夾取鏈不符：OB._grasp0={OB._grasp0}、PCF._g0={PCF._g0}")
    PCF._g0 = grasp_lazy_seq
    if OB.grasp_box.__globals__["_grasp0"].__globals__["_g0"] is not grasp_lazy_seq:
        raise RuntimeError("grasp_lazy_seq 替換失敗")
