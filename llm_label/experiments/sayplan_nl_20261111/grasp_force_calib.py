#!/usr/bin/python3
"""⚠ 2026-11-11 結果不可用：指墊 TouchSensor 讀值左右不對稱、不隨力矩增加（推測接觸不在指墊，未驗證）；感測器已從 proto 移除，本程式不能再跑。
grasp_force_calib.py — 校正「夾爪馬達可用力矩 ↔ 指墊夾持力」（使用者 2026-11-11「好」：目標夾持力 125 N＝原廠上限、摩擦維持 1，用量的不用算的）。
前置：llm_label/ros2/grasp_webots_launch.py 在跑，world 用 protos/llm_label/Robotiq2f140GripperF.proto（指墊 TouchSensor force）。
每個力矩 τ（--torques）：
  1. 張爪、回 HOME，生成物體（--name，預設 002_master_chef_can；yaw 0；同 grasp_phys_ros2 的 Supervisor 與 SETTLE），
  2. 送 grasp_traj_export.json 該筆的 rrt、下探段（同 grasp_phys_ros2 的 TIME_SCALE），
  3. /ur5e/gripper_torque_limit 設 τ，合爪到 0.7 rad，等 HOLD_S，取最後 WIN_S 秒 /ur5e/gripper_effort 的平均：
     兩指馬達力矩、兩指墊法向力（N）、手指角度；另記合爪前（張開下探到位）WIN_S 秒的指墊讀值當基準。
  4. 不抬起；張爪、回 HOME、移除物體。
輸出：同資料夾 grasp_force_calib.json；stdout 表。只量，不判成敗。
"""
import argparse
import json
import math
import time
from pathlib import Path

import rclpy
from std_msgs.msg import Float64

import grasp_phys_ros2 as P

HERE = Path(__file__).resolve().parent
HOLD_S, WIN_S = 2.0, 0.5


def mean_cols(rows, t_from):
    sel = [r for r in rows if r[0] >= t_from]
    if not sel:
        raise RuntimeError("量測窗內沒有 gripper_effort 訊息")
    return [sum(r[k] for r in sel) / len(sel) for k in range(len(sel[0]))], len(sel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="002_master_chef_can"); ap.add_argument("--yaw", type=int, default=0)
    ap.add_argument("--torques", type=float, nargs="+", default=[0.12, 0.85, 2.0, 4.0, 8.0])
    ap.add_argument("--time-scale", type=float, default=3.0); ap.add_argument("--out", default=str(HERE / "grasp_force_calib.json"))
    a = ap.parse_args()
    rec = [r for r in json.loads((HERE / "grasp_traj_export.json").read_text()) if r["name"] == a.name and r["yaw"] == a.yaw]
    if len(rec) != 1 or not rec[0]["traj"]:
        raise RuntimeError(f"grasp_traj_export.json 找不到 {a.name} yaw {a.yaw} 的軌跡")
    segs = rec[0]["traj"]
    rclpy.init(); n = P.N(); sup = P.Sup(); tq = n.create_publisher(Float64, "/ur5e/gripper_torque_limit", 10)
    for ac in (n.arm, n.grip):
        if not ac.wait_for_server(timeout_sec=30):
            raise RuntimeError("找不到 follow_joint_trajectory action")
    home = [[math.radians(v) for v in P.HOME]]; out = []
    for t in a.torques:
        n.run(n.grip, P.G, [[0.0, 0.0]], [1.0]); n.run(n.arm, P.J, home, [3.0])
        sup.cmd(cmd="spawn", name=a.name, x=P.POS[0], y=P.POS[1], z=0.0, yaw=math.radians(a.yaw))
        p0 = sup.cmd(cmd="wait", sec=P.SETTLE)["pos"]
        n.arm_seg(segs[0], a.time_scale); n.arm_seg(segs[1], a.time_scale)
        n.trace = []; n.wait(WIN_S + 0.1)
        base, nb = mean_cols(n.trace, n.trace[-1][0] - WIN_S)
        tq.publish(Float64(data=float(t))); n.wait(0.3)
        n.trace = []; n.run(n.grip, P.G, [[P.CLOSE_POS, P.CLOSE_POS]], [1.0]); n.wait(HOLD_S)
        m, nm = mean_cols(n.trace, n.trace[-1][0] - WIN_S); n.trace = None
        p1 = sup.cmd(cmd="pose")["pos"]
        if abs(m[7] - t) > 1e-9:
            raise RuntimeError(f"plugin 回報可用力矩 {m[7]} ≠ 設定 {t}")
        n.run(n.grip, P.G, [[0.0, 0.0]], [1.0]); n.run(n.arm, P.J, home, [5.0]); sup.cmd(cmd="remove")
        r = dict(torque_set=t, finger_deg=[math.degrees(m[1]), math.degrees(m[2])], motor_torque=[m[3], m[4]], pad_force=[m[5], m[6]],
                 pad_force_open_baseline=[base[5], base[6]], n_samples=nm, n_baseline=nb, p0=p0, p_closed=p1)
        out.append(r)
        print(f"τ={t:5.2f}  馬達力矩 {m[3]:+.3f}/{m[4]:+.3f}  指墊力 {m[5]:7.2f}/{m[6]:7.2f} N（張開基準 {base[5]:.2f}/{base[6]:.2f}）  "
              f"手指 {m[1]:.3f}/{m[2]:.3f} rad  物體位移 {math.dist(p0, p1) * 100:.1f} cm  (n={nm})", flush=True)
        Path(a.out).write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, name=a.name, yaw=a.yaw, hold_s=HOLD_S, win_s=WIN_S,
                                                               time_scale=a.time_scale, proto="protos/llm_label/Robotiq2f140GripperF.proto"),
                                               rows=out), indent=1, ensure_ascii=False))
    tq.publish(Float64(data=0.85)); n.wait(0.3)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
