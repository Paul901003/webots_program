#!/usr/bin/python3
"""real_r5_d_bounds.py — R5-2 診斷：每個視角「場景中心距底座 d」的可用範圍（二分法求邊界，不逐格掃）。★ 新檔（2026-12-10）。
可用＝最接近「模擬關節＋底座 (psi−180°)」的 IK 解存在、與模擬關節差 ≤ DMAX_DEG、且 move_group /check_state_validity 有效（含工作空間球）。
假設每視角可用的 d 是一段區間（以 d0 為內點；d0 不可用則回報）。邊界以二分法逼近到 TOL_M。
其餘定義（world、X、IK、球）完全沿用 real_plan_viewpoints_r5.py（import 其函式與常數）。方向 psi 不影響（整組視角隨底座方位剛體旋轉）→ 固定 135。
需先開 planning_realcam_nodup_launch.py。用法：/usr/bin/python3 llm_label/real_robot/real_r5_d_bounds.py --d0 0.70 --out llm_label/real_robot/runs/r5/d_bounds.json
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

DMAX_DEG, TOL_M, LO, HI, PSI = 60.0, 0.002, 0.45, 0.95, 135.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--d0", type=float, required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    import rclpy
    from rclpy.node import Node
    from moveit_msgs.srv import GetStateValidity, ApplyPlanningScene
    from moveit_msgs.msg import RobotState, PlanningScene, CollisionObject
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose
    from sensor_msgs.msg import JointState
    rclpy.init(); nd = Node("real_r5_d_bounds")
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
    psi = math.radians(PSI); dpan = psi - math.pi
    P = json.loads(R.PATHS.read_text()); S = json.loads(R.SELECTED.read_text())["selected"]
    ends = {seg["to_id"]: np.array(seg["waypoints"][-1]["positions"]) for seg in P["paths"] if seg["to_id"] != "home"}
    radius = {i + 1: (v.get("radius_m") or v.get("meta", {}).get("radius_m")) for i, v in enumerate(S)}

    def feasible(vid, d):
        Twb = np.eye(4); c, s = math.cos(-psi), math.sin(-psi); Twb[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; Twb[:3, 3] = [0.35 - d, 0, 0]
        ctr_bl = [-d * math.cos(psi), -d * math.sin(psi), 0.0]
        q = ends[vid]; Tw = R.cam_pose_fk(q)
        Rr = np.column_stack([np.cross(-Tw[:3, 2], Tw[:3, 0]), -Tw[:3, 2], Tw[:3, 0]]); Tc = np.eye(4); Tc[:3, :3] = Rr; Tc[:3, 3] = Tw[:3, 3]
        Tf = np.linalg.inv(Twb) @ Tc @ np.linalg.inv(X); seed = q.copy(); seed[0] += dpan
        sols = [seed + ((x - seed + math.pi) % (2 * math.pi) - math.pi) for x in IK.ik8(Tf)]
        if not sols:
            return False, "無 IK 解"
        b = min(sols, key=lambda x: np.abs(x - seed).max()); dm = math.degrees(np.abs(b - seed).max())
        if dm > DMAX_DEG:
            return False, f"最近解差 {dm:.0f}°"
        sc = PlanningScene(); sc.is_diff = True
        co = CollisionObject(); co.header.frame_id = "world"; co.id = "ycb_workspace_sphere"; co.operation = CollisionObject.ADD
        pr = SolidPrimitive(); pr.type = SolidPrimitive.SPHERE; pr.dimensions = [float(radius[vid] - R.WS_OFFSET)]
        po = Pose(); po.position.x, po.position.y, po.position.z = ctr_bl; po.orientation.w = 1.0
        co.primitives = [pr]; co.primitive_poses = [po]; sc.world.collision_objects.append(co)
        rq = ApplyPlanningScene.Request(); rq.scene = sc; call(s_cli, rq)
        rq = GetStateValidity.Request(); rq.group_name = "ur5e_arm"; rq.robot_state = RobotState(joint_state=JointState(name=R.J, position=[float(v) for v in b]))
        r = call(v_cli, rq)
        return (True, f"差 {dm:.0f}°") if r.valid else (False, "碰撞 " + ",".join(sorted({f"{c.contact_body_1}↔{c.contact_body_2}" for c in r.contacts})[:2]))

    def edge(vid, good, bad):   # good 可用、bad 不可用，二分逼近邊界
        n = 0; why = None
        while abs(good - bad) > TOL_M:
            m = (good + bad) / 2; ok, w = feasible(vid, m); n += 1
            if ok:
                good = m
            else:
                bad, why = m, w
        return round(good, 4), why, n

    rows = []
    for vid in [seg["to_id"] for seg in P["paths"] if seg["to_id"] != "home"]:
        name = R.el_az_name(R.cam_pose_fk(ends[vid])[:3, 3], R.TARGET)
        ok0, w0 = feasible(vid, a.d0)
        if not ok0:
            rows.append(dict(id=vid, name=name, d0_ok=False, d0_why=w0)); print(f"{name:18s} d0={a.d0} 不可用：{w0}"); continue
        okl, wl = feasible(vid, LO); okh, wh = feasible(vid, HI)
        lo = (LO, None, 0) if okl else edge(vid, a.d0, LO)
        hi = (HI, None, 0) if okh else edge(vid, a.d0, HI)
        rows.append(dict(id=vid, name=name, d0_ok=True, d_lo=lo[0], lo_why=lo[1] or wl, d_hi=hi[0], hi_why=hi[1] or wh, evals=lo[2] + hi[2] + 3))
        print(f"{name:18s} 可用 d ∈ [{lo[0]:.3f}, {hi[0]:.3f}]　下界外：{lo[1] or ('到 ' + str(LO) + ' 都可用')}；上界外：{hi[1] or ('到 ' + str(HI) + ' 都可用')}", flush=True)
    okr = [r for r in rows if r["d0_ok"]]
    lo_all = max(r["d_lo"] for r in okr) if okr else None; hi_all = min(r["d_hi"] for r in okr) if okr else None
    summary = dict(all_d0_ok=len(okr) == len(rows), d_lo_all=lo_all, d_hi_all=hi_all, feasible=bool(okr) and len(okr) == len(rows) and lo_all <= hi_all)
    print(f"全部 12 視角共同可用 d：[{lo_all}, {hi_all}]  → {'有交集' if summary['feasible'] else '無交集'}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(rows=rows, summary=summary, build_meta=dict(script="llm_label/real_robot/real_r5_d_bounds.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                                                                                d0=a.d0, dmax_deg=DMAX_DEG, tol_m=TOL_M, lo=LO, hi=HI, psi=PSI, argv=sys.argv)), indent=1, ensure_ascii=False))
    print(f"→ {out}"); rclpy.shutdown()


if __name__ == "__main__":
    main()
