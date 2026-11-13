#!/usr/bin/python3
"""grasp_collision_cmp.py — 比較物體碰撞體（原 Box／YCB 原始網格／簡化網格）對模擬速度與夾取的影響（2026-11-12 使用者「好」）。
背景：grasp_contact_diag.json 證實 pudding_box 合爪時手指壓在 _make_vrml 的軸對齊 Box（13.8×12.9 cm）頂面，實物最小外接矩形 11.3×9.0 cm。
官方文件 docs/reference/solid.md（R2025a）：「If there are too many faces the simulation becomes slow and error-prone.」—— 本程式實測多慢。
前置：grasp_webots_launch.py 在跑（WEBOTS_GUI=0）；Supervisor 支援 spawn collision、mode、wait 回 wall。
每個變體（同物體、同 yaw、同軌跡 grasp_traj_export.json、TIME_SCALE 3、TORQUE 0.85）：
  1. 模擬切 FAST（不鎖即時，才量得到速度上限）；張爪回 HOME；生成；wait SETTLE → p_settle；再 wait IDLE_S → 量 idle 速度（模擬秒/實際秒）與 z 漂移。
  2. rrt、下探；合爪（1 s）；detect_grip（同 grasp_phys_ros2，⚠ 該判定有「卡在全開也判 object」的已知漏洞，故另記手指角度）。
  3. wait CONTACT_S（手指壓著物體）→ 量接觸中速度。
  4. 判定 object 才抬起；wait HOLD_S → 量抬起中速度、p1、dz。
  5. 張爪回 HOME、移除；最後切回 REAL_TIME。
輸出：同資料夾 grasp_collision_cmp.json；stdout 表。只量不判優劣。
"""
import argparse
import json
import math
from pathlib import Path

import rclpy
from std_msgs.msg import Float64

import grasp_phys_ros2 as P

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
IDLE_S, CONTACT_S, HOLD_S = 3.0, 2.0, 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="008_pudding_box"); ap.add_argument("--yaw", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "grasp_collision_cmp.json"))
    a = ap.parse_args()
    variants = [("box_orig", None),
                ("mesh_16k", str(REPO / "urdfs" / "ycb_assets" / a.name / "google_16k" / "textured.obj")),
                ("mesh_f1000", str(HERE / "collision_meshes" / f"{a.name}_f1000.obj"))]
    rec = [r for r in json.loads((HERE / "grasp_traj_export.json").read_text()) if r["name"] == a.name and r["yaw"] == a.yaw]
    if len(rec) != 1 or not rec[0]["traj"]:
        raise RuntimeError(f"找不到 {a.name} yaw {a.yaw} 的軌跡")
    segs = rec[0]["traj"]
    rclpy.init(); n = P.N(); sup = P.Sup(); tq = n.create_publisher(Float64, "/ur5e/gripper_torque_limit", 10)
    for ac in (n.arm, n.grip):
        if not ac.wait_for_server(timeout_sec=30):
            raise RuntimeError("找不到 follow_joint_trajectory action")
    tq.publish(Float64(data=P.TORQUE)); n.wait(0.3)
    home = [[math.radians(v) for v in P.HOME]]; out = []
    sup.cmd(cmd="mode", fast=True)
    try:
        for tag, col in variants:
            n.run(n.grip, P.G, [[0.0, 0.0]], [1.0]); n.run(n.arm, P.J, home, [3.0])
            kw = dict(collision=col) if col else {}
            sup.cmd(cmd="spawn", name=a.name, x=P.POS[0], y=P.POS[1], z=0.0, yaw=math.radians(a.yaw), **kw)
            p_settle = sup.cmd(cmd="wait", sec=P.SETTLE)["pos"]
            w = sup.cmd(cmd="wait", sec=IDLE_S); p_idle = w["pos"]; sp_idle = IDLE_S / w["wall"]
            n.arm_seg(segs[0], 3.0); n.arm_seg(segs[1], 3.0)
            n.trace = []
            n.run(n.grip, P.G, [[P.CLOSE_POS, P.CLOSE_POS]], [1.0]); grip, _ = n.detect_grip(); f_closed = n.fingers()
            w = sup.cmd(cmd="wait", sec=CONTACT_S); sp_contact = CONTACT_S / w["wall"]
            sp_hold = None
            if grip == "object":
                n.arm_seg(segs[3], 3.0); w = sup.cmd(cmd="wait", sec=HOLD_S); sp_hold = HOLD_S / w["wall"]
            n.trace = None
            p1 = sup.cmd(cmd="pose")["pos"]; f_lift = n.fingers()
            n.run(n.grip, P.G, [[0.0, 0.0]], [1.0]); n.run(n.arm, P.J, home, [5.0]); sup.cmd(cmd="remove")
            r = dict(variant=tag, collision=col, speed_idle=round(sp_idle, 2), speed_contact=round(sp_contact, 2),
                     speed_hold=None if sp_hold is None else round(sp_hold, 2), z_settle=p_settle[2], z_drift_idle=round(p_idle[2] - p_settle[2], 5),
                     grip_detect=grip, fingers_closed=f_closed, fingers_after_lift=f_lift, dz=round(p1[2] - p_settle[2], 4),
                     close_finger_planned=rec[0]["close_finger"])
            out.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
            Path(a.out).write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, name=a.name, yaw=a.yaw, idle_s=IDLE_S,
                                                                   contact_s=CONTACT_S, hold_s=HOLD_S, torque=P.TORQUE, mode="FAST"),
                                                   rows=out), indent=1, ensure_ascii=False))
    finally:
        sup.cmd(cmd="mode", fast=False)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
