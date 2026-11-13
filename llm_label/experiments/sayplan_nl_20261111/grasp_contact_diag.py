#!/usr/bin/python3
"""grasp_contact_diag.py — 診斷「合爪時手指卡在全開 −0.01 rad」（2026-11-12 使用者「好」）。
現象（grasp_phys_ros2.json）：pudding_box、banana、spatula、兩支螺絲起子 合爪後至少一指停在 −0.01，馬達力矩回報 2.5–23 N·m（上限 0.85）。
做法：步驟同 grasp_phys_ros2.py（同軌跡、TIME_SCALE、SETTLE、TORQUE），但不抬起；在以下時點向 Supervisor 要接觸點（cmd contacts）：
  A 下探到位、合爪前；B 合爪指令完成（1 s）；C 再等 1 s。每時點另記兩指角度/力矩（/ur5e/gripper_effort 最後一筆）、物體位置。
接觸點 robot＝UR5e 含夾爪全部 Solid 的接觸點（節點名＝Solid name）；object＝物體的接觸點。只印/存原始資料，不判定。
輸出：--out（預設 scratchpad 外的同資料夾 grasp_contact_diag.json）。
"""
import argparse
import json
import math
from pathlib import Path

import rclpy
from std_msgs.msg import Float64

import grasp_phys_ros2 as P

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="008_pudding_box"); ap.add_argument("--yaw", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "grasp_contact_diag.json"))
    ap.add_argument("--obb", help="collision_obb.json：以貼合旋轉 Box 當碰撞體（2026-11-12 加）")
    a = ap.parse_args()
    rec = [r for r in json.loads((HERE / "grasp_traj_export.json").read_text()) if r["name"] == a.name and r["yaw"] == a.yaw]
    if len(rec) != 1 or not rec[0]["traj"]:
        raise RuntimeError(f"找不到 {a.name} yaw {a.yaw} 的軌跡")
    segs = rec[0]["traj"]
    rclpy.init(); n = P.N(); sup = P.Sup(); tq = n.create_publisher(Float64, "/ur5e/gripper_torque_limit", 10)
    for ac in (n.arm, n.grip):
        if not ac.wait_for_server(timeout_sec=30):
            raise RuntimeError("找不到 follow_joint_trajectory action")
    tq.publish(Float64(data=P.TORQUE)); n.wait(0.3)
    home = [[math.radians(v) for v in P.HOME]]
    n.run(n.grip, P.G, [[0.0, 0.0]], [1.0]); n.run(n.arm, P.J, home, [3.0])
    sup.cmd(cmd="spawn", name=a.name, x=P.POS[0], y=P.POS[1], z=0.0, yaw=math.radians(a.yaw),
            **(dict(obb=json.loads(Path(a.obb).read_text())["obb"][a.name]) if a.obb else {}))
    p0 = sup.cmd(cmd="wait", sec=P.SETTLE)["pos"]
    n.arm_seg(segs[0], 3.0); n.arm_seg(segs[1], 3.0)
    n.trace = []; snaps = {}

    def snap(tag):
        n.wait(0.1)
        c = sup.cmd(cmd="contacts"); last = n.trace[-1] if n.trace else None
        snaps[tag] = dict(effort_last=last, obj_pos=sup.cmd(cmd="pose")["pos"], robot_contacts=c["robot"], object_contacts=c["object"])
        print(f"== {tag}  手指/力矩 {last[1:5] if last else None}  物體 {snaps[tag]['obj_pos']}")
        for x in c["robot"]:
            print("   robot ", x)
        for x in c["object"]:
            print("   object", x)

    snap("A_before_close")
    n.run(n.grip, P.G, [[P.CLOSE_POS, P.CLOSE_POS]], [1.0]); snap("B_after_close_cmd")
    n.wait(1.0); snap("C_plus_1s")
    n.trace = None
    n.run(n.grip, P.G, [[0.0, 0.0]], [1.0]); n.run(n.arm, P.J, home, [5.0]); sup.cmd(cmd="remove")
    Path(a.out).write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, name=a.name, yaw=a.yaw, torque=P.TORQUE, obb=a.obb,
                                                           close_finger_planned=rec[0]["close_finger"], p0=p0), snaps=snaps), indent=1, ensure_ascii=False))
    rclpy.shutdown()


if __name__ == "__main__":
    main()
