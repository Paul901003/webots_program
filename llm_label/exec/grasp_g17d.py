#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_g17d.py — g17d 夾入深度（使用者 2026-11-09：最終夾取時**指墊頂端**要通過質心；用夾爪估算合爪後的實際位置就知道夾多深）。
grasp_g17.py 不改。g17 的 eval_cand 以「合爪後兩指墊**中點**＝質心」為最深、再往淺試——頂端超過質心約半個指墊長，與使用者規則不符。

本檔 eval_cand_d：只試一個深度——合爪後指墊頂端（FK 指墊碰撞方塊 8 角點沿接近方向 u 最前者）剛好在質心：
  h(fc)＝合爪 fc 時頂端相對兩指墊中點沿 u 的距離（Gripper.corners，FK）；s＝|c−e| − h(fc)；
  fc 隨夾取寬度（由 s 決定的指墊 z 範圍）變，反覆 s→solve_tcp→fc→h 直到 |Δs| < 1e-4 m（最多 10 次，否則 raise）。
  其餘（上抬規則、IK、碰撞、RRT、合爪每 0.05 rad、attach、抬起、回傳格式）與 grasp_g17.eval_cand 相同。
修 2（2026-11-09 篩題第 11 題 stkb3_scene0007 O1 065-g_cups「TCP 反覆計算未收斂」）：faithful.grasp_width 只取 SLICE_N=5 個水平截面，
  會漏掉杯緣等窄高度的最寬處（實測：z∈[0.0915,0.1146] 5 截面得 0.0758 m，0.2 mm 密截面真值 0.0867 m @ z 0.111；
  子區間 [0.0934,0.1146] 反而得 0.0803 > 0.0758，不單調 → 寬度/合爪角/Δ 來回震盪）。寬度低估＝合爪角過大＝指墊穿進物體（合爪時允許夾爪↔目標，檢查抓不到）。
  grasp_width_exact：網格夾在 [z_lo, z_hi] 板內的部分，沿 a 的跨距＝板內原始頂點＋z_lo/z_hi 兩截面頂點的投影跨距（多面體被平面截後極值必在這些點上，精確值）。
  patch() 同時把 faithful.grasp_width 換成它（只影響載入本檔且呼叫 patch 的行程，即 g17d oracle）。
使用：import 本檔後呼叫 patch()，把 grasp_g17.eval_cand 換成 eval_cand_d（grasp_g17.grasp 於呼叫時查模組全域名）。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_g17 as G17                        # noqa: E402

GG, B, C, D, S1 = G17.GG, G17.B, G17.C, G17.D, G17.S1
TIP_ITER, TIP_TOL = 10, 1e-4


_grasp_width0 = F.grasp_width


def grasp_width_exact(mesh_x, a, z_lo, z_hi):
    """回傳 (寬度, [各來源跨距]) 介面同 faithful.grasp_width；板內無任何點則 raise RuntimeError。"""
    a = np.asarray(a, float); v = np.asarray(mesh_x.vertices)
    pts = [v[(v[:, 2] >= z_lo) & (v[:, 2] <= z_hi)]]
    for z in (z_lo, z_hi):
        sec = mesh_x.section(plane_origin=[0, 0, float(z)], plane_normal=[0, 0, 1.0])
        if sec is not None and len(sec.vertices):
            pts.append(np.asarray(sec.vertices))
    P = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(P) < 2:
        raise RuntimeError(f"指墊 z 範圍 [{z_lo:.4f},{z_hi:.4f}] 內物體無截面")
    w = float(np.ptp(P @ a))
    return w, [w]


def tip_offset(Gr, u, k, fc):
    """合爪 fc 時指墊頂端相對兩指墊中點沿 u 的距離（與手臂姿態無關）。"""
    g = np.zeros(3)
    P = Gr.pads_world(g, u, k, fc)
    mid = (P[0][:3, 3] + P[1][:3, 3]) / 2
    return float(((Gr.corners(g, u, k, fc) - mid) @ u).max())


def tip_depth(Gr, mesh_x, e, u, a, dc):
    s, h = dc, 0.0
    for _ in range(TIP_ITER):
        _, fc, _, _ = G17.solve_tcp(Gr, mesh_x, e, u, a, s, 0.0)
        h = tip_offset(Gr, u, a, fc)
        s_new = dc - h
        if abs(s_new - s) < TIP_TOL:
            return s_new, h
        s = s_new
    raise ValueError(f"頂端深度反覆計算未收斂（dc={dc:.4f}, s={s:.4f}）")


def eval_cand_d(S, Gr, x, oid, cand, c, mesh_x, meshes, supports, objs_all, q0, T):
    u, a = cand["u"], cand["a"]
    e = D.entry_point(mesh_x.convex_hull, c, u)                         # 同 g17：凸包入口點只當深度基準
    dc = float((c - e) @ u)
    if dc < 0:
        raise ValueError(f"入口點在質心之後（{dc:.4f}）")
    try:
        s, h_tip = tip_depth(Gr, mesh_x, e, u, a, dc)
    except RuntimeError as ex:                                          # 寬度/合爪角求不到（同 g17 記 no_grasp_width）
        return dict(ok=False, gate="failed", ref="table", depth_centroid=dc,
                    depths_tried=[dict(depth=None, res="no_grasp_width")], attempts=[dict(gate="no_grasp_width", err=str(ex))])
    top = float(mesh_x.vertices[:, 2].max())
    floor = max([0.0] + [float(meshes[z].vertices[:, 2].max()) for z in supports])
    attempts, outs = [], []
    dlt, raised_by, res = 0.0, ("support" if supports else "table"), None
    while res is None:
        try:
            g, fc, w, Dl = G17.solve_tcp(Gr, mesh_x, e, u, a, s, dlt)
        except RuntimeError as ex:
            attempts.append(dict(gate="no_grasp_width", depth=s, delta=dlt, err=str(ex))); res = "no_grasp_width"; break
        zmin = float(Gr.corners(g, u, a, 0.0)[:, 2].min())
        if zmin < floor + GG.TABLE_CLEAR:
            dlt += GG.D_STEP; continue
        if zmin > top - GG.MIN_OVERLAP:
            res = f"no_grasp_height_{raised_by}"; break
        p_pre = g - B.APPROACH_D * u
        n_ik, retry = 0, False
        for sgn in (1, -1):
            k = sgn * a
            for q_g in C.ik_all(S1.tcp_frame(g, u, k), q0):
                n_ik += 1
                ok, rec = G17.try_ik(S, x, oid, g, p_pre, u, k, fc, e, q_g, q0, supports, objs_all, T)
                rec.update(sign=sgn, delta=round(dlt, 4), depth=round(s, 4), width=w, shift=Dl)
                attempts.append(rec)
                if ok:
                    return dict(ok=True, gate="ok", grasp_point=g.tolist(), prep=p_pre.tolist(), entry=e.tolist(), u=u.tolist(),
                                k=k.tolist(), depth=s, depth_centroid=dc, tip_offset=h_tip, delta=dlt, sign=sgn,
                                depths_tried=[dict(depth=s, res="ok")], attempts=attempts,
                                **{k_: v for k_, v in rec.items() if k_ not in ("sign", "delta", "gate", "depth")})
                if rec["gate"] == "closing_contact":
                    if rec["raise_"]:
                        retry = True
                        if "table" not in rec["objs"]:
                            raised_by = "support"
                    else:
                        rec["gate"], rec["stage"] = "no_path", "closing"
        if n_ik == 0:
            res = "no_ik"
        elif not retry:
            res = "failed"
        else:
            dlt += GG.D_STEP
    outs.append(dict(depth=s, res=res))
    rs = [o["res"] for o in outs]
    gate = ("failed" if "failed" in rs else "no_ik" if "no_ik" in rs else
            "no_grasp_height" if any(r.startswith("no_grasp_height") for r in rs) else "failed")
    ref = "support" if "no_grasp_height_support" in rs else "table"
    return dict(ok=False, gate=gate, ref=ref, depth_centroid=dc, tip_offset=h_tip, depths_tried=outs, attempts=attempts)


def patch():
    G17.eval_cand = eval_cand_d
    F.grasp_width = grasp_width_exact
