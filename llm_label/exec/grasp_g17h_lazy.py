#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_g17h_lazy.py — g17h 夾取規則不變（θ 由正上方往斜：90→75→60→45，同 θ 依面積），只改「什麼時候算」（使用者 2026-11-09）。
grasp_g17h.py（第一輪 331 題用的版本）：先把全部 θ 的候選姿態都算完（grasp_g17f.poses）再排序，正上方就成功時斜的白算。
本檔：依 θ 由大到小一組一組算——算完該 θ 的候選（OBB 兩軸 × h± × ±a）、組內依 (−面積, 候選序, −sign) 排序、逐一試 IK/路徑；
有一個成功就停，後面 θ 不算；整組都不行才算下一個 θ。嘗試順序與 grasp_g17h 完全相同，所以選中夾法、可行與否應相同
（驗證：與 data/eval/llm_label_tasks_t2_g17h_feasible 逐題比對）。
差別只在記錄：成功時，沒算到的候選在 candidates 記 gate="not_computed"（g17h 記算出的關卡或 untried）；失敗時每組都算，記錄相同。
單一候選的計算（g17f.pose_f）、手臂檢查（arm_free）、路徑（path_f）都直接呼叫 grasp_g17f，不改。grasp_g17f.py / grasp_g17h.py 不改。
使用：import 後 patch()（grasp_g17.grasp ← grasp_h_lazy）。
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_g17 as G17                        # noqa: E402
import grasp_g17f as Ff                        # noqa: E402

E, B, C, S1, GG = Ff.E, Ff.B, Ff.C, Ff.S1, Ff.GG


def poses_theta(H, Gr, x, sg, meshes, cands, theta, supports, c, bb, tgt, scene, floor, top):
    """與 grasp_g17f.poses 迴圈相同，只算 θ==theta 的候選；候選序 i 用全部候選中的原序。回傳 (good, {i: 該候選各列})。"""
    mesh = meshes[x]
    allr, good = {}, []
    for i, cd in enumerate(cands):
        if "skipped" in cd or cd["theta"] != theta:
            continue
        P = E.plan_pose(Gr, bb, mesh, cd, c, floor)
        meta = dict(axis=cd["axis"], theta=cd["theta"], h_sign=cd["h_sign"])
        if P["gate"]:
            allr[i] = [dict(meta, sign=None, gate=P["gate"], ref="support" if supports else "table")]; continue
        for sgn in (1, -1):
            k = sgn * np.asarray(cd["a"], float)
            r = Ff.pose_f(H, P, cd, k, c, bb, mesh, tgt, scene, floor, top)
            r.update(meta, sign=sgn, P=P, cd=cd, k=k, i=i, ref="support" if supports else "table")
            allr.setdefault(i, []).append(r)
            if r["gate"] is None:
                good.append(r)
    good.sort(key=lambda r: (-r["area"], r["i"], -r["sign"]))
    return good, allr


def grasp_h_lazy(S, Gr, x, present, sg, meshes, objs_all, q0):
    oid = f"O{x}"
    G17.setup(S, present, objs_all)
    T = dict(plan_joint=[], cartesian=[]); n0 = S.n_checks; t0 = time.perf_counter()
    H = Ff.hand(S, Gr)
    supports = [z for z in present if sg["on"][x][z]]
    c = np.array(sg["nodes"][x]["centroid_m"]); mesh = meshes[x]
    cands, _ = GG.candidates(mesh, c)
    bb = E.BBox(mesh); tgt = Ff.mesh_obj(mesh)
    scene = [("table", Ff.table_obj())] + [(f"O{z}", Ff.mesh_obj(meshes[z])) for z in present if z != x]
    floor = max([0.0] + [float(meshes[z].vertices[:, 2].max()) for z in supports])
    top = float(mesh.vertices[:, 2].max())
    scene_all = scene + [(oid, tgt)]
    rows_by_i = {i: [dict(axis=cd["axis"], skipped=cd["skipped"], width=cd["width"])] for i, cd in enumerate(cands) if "skipped" in cd}
    thetas = sorted({cd["theta"] for cd in cands if "skipped" not in cd}, reverse=True)
    chosen, tried, done = None, {}, set()
    t_pose = []
    try:
        for th in thetas:
            tp = time.perf_counter()
            good, rows = poses_theta(H, Gr, x, sg, meshes, cands, th, supports, c, bb, tgt, scene, floor, top)
            t_pose.append(round(time.perf_counter() - tp, 3)); rows_by_i.update(rows); done.add(th)
            for r in good:
                cd, k, P, g = r["cd"], r["k"], r["P"], r["grasp_point"]
                u = np.asarray(cd["u"], float); e = P["e"]
                p_pre = g - B.APPROACH_D * u
                att = []
                sols = C.ik_all(S1.tcp_frame(g, u, k), q0)
                for q_g in sols:
                    objs = Ff.arm_free(S, H.geoms, q_g, [0.0, r["close_finger"]], scene_all)
                    if objs:
                        att.append(dict(gate="collision", objs=objs)); continue
                    ok, rec = Ff.path_f(S, x, oid, g, p_pre, u, k, e, q_g, q0, r["close_finger"], supports, objs_all, T)
                    att.append({k_: v for k_, v in rec.items() if k_ != "traj"})
                    if ok:
                        tip = float((Gr.corners(g, u, k, r["close_finger"]) @ u).max() - c @ u)
                        chosen = dict(axis=r["axis"], theta=r["theta"], h_sign=r["h_sign"], grasp_point=g.tolist(), prep=p_pre.tolist(),
                                      entry=e.tolist(), u=u.tolist(), k=k.tolist(), depth=r["depth"], depth_plan=r["depth_plan"],
                                      depth_limited=r["depth_limited"], limit_f=r["limit_f"], depth_centroid=P["dc"], bbox_len_u=P["L"],
                                      depth_fk=rec["depth_fk"], delta=r["delta"], sign=r["sign"], close_finger=r["close_finger"],
                                      contact_finger=r["contact_finger"], contact_links=r["contact_links"], fc_bbox=P["fc_bbox"],
                                      area=r["area"], area_max=P["area_max"], tip_past_centroid=tip, q_grasp=rec["q_grasp"],
                                      q_end=rec["q_end"], moveit_check=rec["moveit_check"], traj=rec["traj"])
                        break
                tried[(r["i"], r["sign"])] = dict(n_ik=len(sols), attempts=att)
                if chosen:
                    break
            if chosen:
                break
    finally:
        S.clear()
    allr = [r for i in sorted(rows_by_i) for r in rows_by_i[i]]          # 還原 g17f.poses 的候選原序（回饋文字順序一致）
    res = Ff.summarize_rows(allr, tried)
    res += [dict(axis=cd["axis"], theta=cd["theta"], h_sign=cd["h_sign"], sign=None, ok=False, gate="not_computed", attempts=[])
            for cd in cands if "skipped" not in cd and cd["theta"] not in done]
    return dict(graspable=chosen is not None, chosen=chosen, supports=supports, candidates=res,
                summary=None if chosen else G17.summarize(res), n_checks=S.n_checks - n0,
                t_plan_joint=T["plan_joint"], t_cartesian=T["cartesian"], t_pose=t_pose, t_total=round(time.perf_counter() - t0, 3))


def patch():
    G17.grasp = grasp_h_lazy
