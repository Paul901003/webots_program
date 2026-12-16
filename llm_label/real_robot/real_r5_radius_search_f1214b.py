#!/usr/bin/python3
"""real_r5_radius_search_f1214b.py — 12-14：同 f1210h 版，X／桌面／內參改讀 runs/calib/current_3090_f1214b.json、ψ／d 讀 board_center_f1214b.json、MoveIt 開 planning_realcam_f1214b_nodup_launch.py（覆蓋率投影用針孔，未含畸變）。f1210h 版不動。
原說明：real_r5_radius_search_f1210h.py — 場景中心固定在板子（使用者 2026-12-10 選 2），找最大拍攝半徑。★ 新檔（v1 不動）。
  與 v1 差：X＝f1210h 手動採用標定；world z 0＝桌面（Twb z＝−TABLE_Z；工作空間球中心 z＝TABLE_Z）；ψ、d 固定＝板子中心（runs/r5/board_center_f1210h.json）；
  MoveIt 需開 planning_realcam_f1210h_nodup_launch.py。r 搜尋判準：12 視角 d 區間交集包含 [d−MARGIN_D, d+MARGIN_D]（兩側各留 5 mm），在 [R_LO, 0.65] 二分最大 r。
原說明：real_r5_radius_search.py — R5-2：找實機最大可用拍攝半徑 r 與場景中心距離 d（使用者 2026-12-10「可以」：半徑依實機夾爪不碰工作空間重算、取越大越好）。★ 新檔。
視角方向（el/az 與相機朝向）＝A-3（模擬 A-4 終點的相機位姿）；只改相機到 TARGET 的距離為 r（沿原視線）。工作空間球半徑固定 0.35（＝模擬 0.65−0.30）。
可用（同 real_r5_d_bounds.py）：最接近「模擬關節＋底座 −45°」的 IK 解存在、差 ≤ 60°、move_group /check_state_validity 有效（自碰撞、桌面、工作空間球）。
給定 r：每視角以二分法求可用 d 區間（起點依序試 D0S，找到第一個可用的當內點；全部不可用＝該視角在此 r 無解），取 12 視角交集。
r 搜尋：先驗 R_START 可行（交集非空），再在 [R_START, 0.65] 二分「交集非空」到 TOL_R（假設可行 r 為一段區間）。
最後在選定 r、交集中點 d 出 12 視角關節與碰撞接觸，並算覆蓋（工作空間球 z≥0 在實機畫面內比例，出廠內參）。
需先開 planning_realcam_nodup_launch.py。用法：/usr/bin/python3 llm_label/real_robot/real_r5_radius_search.py --out llm_label/real_robot/runs/r5/radius_search.json
"""
import argparse
import datetime
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_plan_viewpoints_r5 as R  # noqa: E402
import ur_ik_analytic as IK  # noqa: E402

DMAX_DEG, TOL_D, TOL_R, LO, HI, WS_R = 60.0, 0.002, 0.005, 0.45, 0.95, 0.35
BC = json.loads((HERE / "runs" / "r5" / "board_center_f1214b.json").read_text()); PSI, DFIX = BC["psi_deg"], BC["d_m"]
CUR = json.loads((HERE / "runs" / "calib" / "current_3090_f1214b.json").read_text())
TABLE_Z, MARGIN_D, R_LO = CUR["table"]["table_z_m"], 0.005, 0.50
R.X_T = [-0.032857, -0.059851, 0.069099]; R.X_RPY = [-0.000294, 0.007379, -0.002809]   # ＝CUR X_flange_cam（main 開頭核對）
D0S = (0.70, 0.62, 0.80, 0.55)
R_START = 0.57   # 估計：0.35＋（相機→指尖約 0.19，模擬 0.27−實機前移 0.085）＋留 3 cm
FX, FY, CX, CY = CUR["K"][0][0], CUR["K"][1][1], CUR["K"][0][2], CUR["K"][1][2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--r-fixed", type=float, default=None, help="不搜尋，只評估這個 r"); ap.add_argument("--r-lo", type=float, default=R_LO, help="二分下界（須可行；0.50 實測指尖進工作空間球）"); a = ap.parse_args(); out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    import rclpy
    from rclpy.node import Node
    from moveit_msgs.srv import GetStateValidity, ApplyPlanningScene
    from moveit_msgs.msg import RobotState, PlanningScene, CollisionObject
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose
    from sensor_msgs.msg import JointState
    rclpy.init(); nd = Node("real_r5_radius_search")
    v_cli = nd.create_client(GetStateValidity, "/check_state_validity"); s_cli = nd.create_client(ApplyPlanningScene, "/apply_planning_scene")
    for cl in (v_cli, s_cli):
        if not cl.wait_for_service(timeout_sec=20):
            raise RuntimeError("move_group 沒開")

    def call(cl, req):
        f = cl.call_async(req); rclpy.spin_until_future_complete(nd, f, timeout_sec=30)
        if f.result() is None:
            raise RuntimeError("服務逾時")
        return f.result()

    X = np.eye(4); X[:3, :3] = R.rpy_mat(R.X_RPY); X[:3, 3] = R.X_T
    if np.abs(X - np.array(CUR["X_flange_cam"])).max() > 1e-5:
        raise RuntimeError("X 與 current_3090_f1214b.json 不一致")
    psi = math.radians(PSI); dpan = psi - math.pi
    P = json.loads(R.PATHS.read_text())
    vids = [seg["to_id"] for seg in P["paths"] if seg["to_id"] != "home"]
    ends = {seg["to_id"]: np.array(seg["waypoints"][-1]["positions"]) for seg in P["paths"] if seg["to_id"] != "home"}
    names = {v: R.el_az_name(R.cam_pose_fk(ends[v])[:3, 3], R.TARGET) for v in vids}
    sphere_d = [None]

    def cam_target(vid, r):
        Tw = R.cam_pose_fk(ends[vid]); u = Tw[:3, 3] - R.TARGET; u /= np.linalg.norm(u)
        Rr = np.column_stack([np.cross(-Tw[:3, 2], Tw[:3, 0]), -Tw[:3, 2], Tw[:3, 0]])
        Tc = np.eye(4); Tc[:3, :3] = Rr; Tc[:3, 3] = R.TARGET + u * r; return Tc

    def solve(vid, r, d):
        Twb = np.eye(4); c, s = math.cos(-psi), math.sin(-psi); Twb[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; Twb[:3, 3] = [0.35 - d, 0, -TABLE_Z]
        Tf = np.linalg.inv(Twb) @ cam_target(vid, r) @ np.linalg.inv(X); seed = ends[vid].copy(); seed[0] += dpan
        sols = [seed + ((x - seed + math.pi) % (2 * math.pi) - math.pi) for x in IK.ik8(Tf)]
        if not sols:
            return None, None, "無 IK 解"
        b = min(sols, key=lambda x: np.abs(x - seed).max()); dm = math.degrees(np.abs(b - seed).max())
        return b, dm, None

    def feasible(vid, r, d):
        b, dm, why = solve(vid, r, d)
        if b is None:
            return False, why, None
        if dm > DMAX_DEG:
            return False, f"最近解差 {dm:.0f}°", None
        if sphere_d[0] != d:
            sc = PlanningScene(); sc.is_diff = True
            co = CollisionObject(); co.header.frame_id = "world"; co.id = "ycb_workspace_sphere"; co.operation = CollisionObject.ADD
            pr = SolidPrimitive(); pr.type = SolidPrimitive.SPHERE; pr.dimensions = [WS_R]
            po = Pose(); po.position.x, po.position.y, po.position.z = -d * math.cos(psi), -d * math.sin(psi), TABLE_Z; po.orientation.w = 1.0
            co.primitives = [pr]; co.primitive_poses = [po]; sc.world.collision_objects.append(co)
            rq = ApplyPlanningScene.Request(); rq.scene = sc; call(s_cli, rq); sphere_d[0] = d
        rq = GetStateValidity.Request(); rq.group_name = "ur5e_arm"; rq.robot_state = RobotState(joint_state=JointState(name=R.J, position=[float(v) for v in b]))
        rr = call(v_cli, rq); ct = sorted({f"{c.contact_body_1}↔{c.contact_body_2}" for c in rr.contacts})
        return (True, f"差 {dm:.0f}°", b) if rr.valid else (False, "碰撞 " + ",".join(ct[:2]), b)

    def interval(vid, r):
        d0 = next((d for d in D0S if feasible(vid, r, d)[0]), None)
        if d0 is None:
            return None, {d: feasible(vid, r, d)[1] for d in D0S}

        def edge(good, bad):
            why = None
            while abs(good - bad) > TOL_D:
                m = (good + bad) / 2; ok, w, _ = feasible(vid, r, m)
                good, bad, why = (m, bad, why) if ok else (good, m, w)
            return good, why
        lo = (LO, "到下限都可用") if feasible(vid, r, LO)[0] else edge(d0, LO)
        hi = (HI, "到上限都可用") if feasible(vid, r, HI)[0] else edge(d0, HI)
        return (lo[0], hi[0]), dict(lo_why=lo[1], hi_why=hi[1])

    def all_intervals(r):
        res = {}
        for v in vids:
            iv, info = interval(v, r); res[v] = (iv, info)
        ivs = [x[0] for x in res.values()]
        if any(iv is None for iv in ivs):
            return res, None
        lo, hi = max(i[0] for i in ivs), min(i[1] for i in ivs)
        return res, ((lo, hi) if lo <= hi else None)

    log = []

    def run(r):
        res, inter = all_intervals(r)
        log.append(dict(r=round(r, 4), intersection=inter, views={names[v]: dict(interval=res[v][0], info=res[v][1]) for v in vids}))
        print(f"r={r:.4f}：交集 {None if inter is None else [round(x, 4) for x in inter]}", flush=True)
        for v in vids:
            iv, info = res[v]
            print(f"   {names[v]:18s} " + (f"d ∈ [{iv[0]:.3f}, {iv[1]:.3f}]（下界外 {info['lo_why']}；上界外 {info['hi_why']}）" if iv else f"無可用 d：{info}"), flush=True)
        return inter

    def ok_r(r):
        inter = run(r)
        return inter is not None and inter[0] <= DFIX - MARGIN_D and inter[1] >= DFIX + MARGIN_D
    if a.r_fixed is not None:
        if not ok_r(a.r_fixed):
            raise RuntimeError(f"r={a.r_fixed} 不含 d={DFIX}±{MARGIN_D}")
        good = a.r_fixed
    else:
        if not ok_r(a.r_lo):
            raise RuntimeError(f"r={a.r_lo} 就不含 d={DFIX}±{MARGIN_D}；見上列各視角")
        good, bad = a.r_lo, 0.65
        if ok_r(bad):
            good = bad
        else:
            while bad - good > TOL_R:
                m = (good + bad) / 2
                if ok_r(m):
                    good = m
                else:
                    bad = m
    rsel = good; inter = [x for x in log if abs(x["r"] - round(rsel, 4)) < 1e-9][-1]["intersection"]; dsel = DFIX
    rng = np.random.default_rng(0); pts = rng.uniform(-WS_R, WS_R, (60000, 3)); pts = pts[(np.linalg.norm(pts, axis=1) <= WS_R) & (pts[:, 2] >= 0)] + R.TARGET
    final = []
    for v in vids:
        ok, why, b = feasible(v, rsel, dsel); Tc = cam_target(v, rsel)
        pr = (np.linalg.inv(Tc) @ np.c_[pts, np.ones(len(pts))].T)[:3]; uu = FX * pr[0] / pr[2] + CX; vv = FY * pr[1] / pr[2] + CY
        cov = float(((pr[2] > 0) & (uu >= 0) & (uu < 1280) & (vv >= 0) & (vv < 720)).mean())
        seed = ends[v].copy(); seed[0] += dpan
        final.append(dict(id=v, name=names[v], ok=ok, why=why, q_deg=None if b is None else np.round(np.degrees(b), 3).tolist(),
                          dmax_vs_sim_deg=None if b is None else round(math.degrees(np.abs(b - seed).max()), 2), coverage=round(cov, 4)))
        print(f"   最終 {names[v]:18s} {'✓' if ok else '✗ ' + why} 差 {final[-1]['dmax_vs_sim_deg']}° 覆蓋 {cov * 100:.1f}%", flush=True)
    if not all(f["ok"] for f in final):
        raise RuntimeError("最終 (r, d) 有視角不可用（不應發生）")
    summ = dict(r=round(rsel, 4), d=round(dsel, 4), d_window=[round(x, 4) for x in inter], d_window_mm=round((inter[1] - inter[0]) * 1000, 1),
                coverage_mean=round(float(np.mean([f["coverage"] for f in final])), 4), coverage_min=round(float(min(f["coverage"] for f in final)), 4))
    print(f"→ 選定 r={summ['r']} d={summ['d']}（d 可用窗 {summ['d_window']}，寬 {summ['d_window_mm']} mm）；覆蓋 平均 {summ['coverage_mean'] * 100:.1f}% 最低 {summ['coverage_min'] * 100:.1f}%")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(summary=summ, final=final, log=log, build_meta=dict(
        script="llm_label/real_robot/real_r5_radius_search_f1214b.py", board_center="runs/r5/board_center_f1214b.json", calib="runs/calib/current_3090_f1214b.json", table_z=TABLE_Z, margin_d=MARGIN_D, spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R5_empty_table.md",
        built=datetime.datetime.now().isoformat(timespec="seconds"), dmax_deg=DMAX_DEG, tol_d=TOL_D, tol_r=TOL_R, d0s=D0S, r_lo=R_LO, ws_r=WS_R, psi=PSI,
        X_t=R.X_T, X_rpy=R.X_RPY, urdf="llm_label/moveit/ur5e_2f140_realcam_f1214b_nodup.urdf.xacro", intrinsics=[FX, FY, CX, CY], argv=sys.argv)), indent=1, ensure_ascii=False))
    print(f"→ {out}"); rclpy.shutdown()


if __name__ == "__main__":
    main()
