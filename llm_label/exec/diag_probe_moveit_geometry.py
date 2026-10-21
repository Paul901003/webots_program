#!/usr/bin/python3.12
"""diag_probe_moveit_geometry.py — 診斷：用小球探測 MoveIt 碰撞檢查「認定」的機器人零件佔據空間。

用途（2026-10-21）：MoveIt 回報姿態 #3 前臂 ↔ 手指碰撞，但 STL 擺上 FK 位置與 MoveIt RViz 顯示都看不到接觸。
做法：手臂固定在指定關節角；在格點上一次放一顆球（world 物體 id=diag_probe），呼叫 /check_state_validity（group ur5e_arm），
  只記錄「涉及 diag_probe」的接觸對，得到每個格點球碰到哪些 robot link。結束時 REMOVE 探測球。
輸出：--out JSON（已存在則 raise）：{joint_deg, grid, radius, probes:[{p, links:[...]}], build_meta}
需求：MoveIt（planning_camfix_launch 或主線 bridge）已啟動；場景中不應有其他物體（會印出確認）。
用法：diag_probe_moveit_geometry.py --joint-deg -9.6 -24.1 11.5 -77.4 -90 -127.1 --out <json> [--limit N]
"""
import argparse
import datetime
import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene, RobotState
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene, GetStateValidity
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
PID = "diag_probe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint-deg", type=float, nargs=6, required=True)
    ap.add_argument("--x", type=float, nargs=3, default=[0.70, 0.90, 0.02], help="min max step")
    ap.add_argument("--y", type=float, nargs=3, default=[-0.10, 0.10, 0.02])
    ap.add_argument("--z", type=float, nargs=3, default=[0.10, 0.47, 0.02])
    ap.add_argument("--radius", type=float, default=0.005)
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 個格點（前期檢查用）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")
    ax = [np.round(np.arange(lo, hi + 1e-9, st), 4) for lo, hi, st in (a.x, a.y, a.z)]
    pts = [(x, y, z) for x in ax[0] for y in ax[1] for z in ax[2]]
    if a.limit:
        pts = pts[:a.limit]

    rclpy.init(); n = rclpy.create_node("diag_probe_moveit_geometry")
    aps = n.create_client(ApplyPlanningScene, "/apply_planning_scene")
    gps = n.create_client(GetPlanningScene, "/get_planning_scene")
    sv = n.create_client(GetStateValidity, "/check_state_validity")
    for c in (aps, gps, sv):
        if not c.wait_for_service(timeout_sec=10):
            raise RuntimeError(f"找不到服務 {c.srv_name}")

    def call(c, r):
        f = c.call_async(r); rclpy.spin_until_future_complete(n, f, timeout_sec=10)
        if f.result() is None:
            raise RuntimeError(f"服務逾時 {c.srv_name}")
        return f.result()

    def objs():
        r = GetPlanningScene.Request(); r.components.components = 1023
        return [o.id for o in call(gps, r).scene.world.collision_objects]

    before = objs()
    print("探測前 world objects:", before, flush=True)
    if before:
        raise RuntimeError("場景中已有物體，先清空再探測")

    def apply(op, p=None):
        co = CollisionObject(); co.id = PID; co.header.frame_id = "world"; co.operation = op
        if op == CollisionObject.ADD:
            pr = SolidPrimitive(); pr.type = SolidPrimitive.SPHERE; pr.dimensions = [a.radius]
            ps = Pose(); ps.position.x, ps.position.y, ps.position.z = p; ps.orientation.w = 1.0
            co.primitives = [pr]; co.primitive_poses = [ps]
        sc = PlanningScene(); sc.is_diff = True; sc.world.collision_objects = [co]
        r = ApplyPlanningScene.Request(); r.scene = sc
        if not call(aps, r).success:
            raise RuntimeError("apply_planning_scene 失敗")

    rs = RobotState(); js = JointState(); js.name = J; js.position = [math.radians(v) for v in a.joint_deg]; rs.joint_state = js
    probes, t0 = [], time.time()
    try:
        for i, p in enumerate(pts):
            apply(CollisionObject.ADD, p)
            if i == 0:
                o = objs()
                if o != [PID]:
                    raise RuntimeError(f"探測球加入後 world objects 異常：{o}")
            r = GetStateValidity.Request(); r.robot_state = rs; r.group_name = "ur5e_arm"
            res = call(sv, r)
            links = sorted({(c.contact_body_2 if c.contact_body_1 == PID else c.contact_body_1)
                            for c in res.contacts if PID in (c.contact_body_1, c.contact_body_2)})
            probes.append(dict(p=[float(v) for v in p], links=links))
            if i < 5 or (i + 1) % 200 == 0:
                print(f"[{i + 1}/{len(pts)}] p={p} links={links} ({time.time() - t0:.1f}s)", flush=True)
    finally:
        apply(CollisionObject.REMOVE)
        print("探測後 world objects:", objs(), flush=True)
        rclpy.try_shutdown()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(joint_deg=a.joint_deg, grid=dict(x=a.x, y=a.y, z=a.z), radius=a.radius, probes=probes,
                                   build_meta=dict(script="llm_label/exec/diag_probe_moveit_geometry.py",
                                                   built=datetime.datetime.now().isoformat(timespec="seconds"),
                                                   n_probes=len(probes), limit=a.limit)), indent=1))
    print(f"寫入 {out}（{len(probes)} 格點）", flush=True)


if __name__ == "__main__":
    main()
