#!/usr/bin/python3
"""rviz_home_pub.py — SPEC_R8c §3：回拍照 HOME 路徑在 RViz 循環播放（/joint_states 10 Hz，照 times 內插，結尾停 1 s；夾爪 0＝張開）。★ 新檔（2026-12-16）。
用法（容器內，已 source ROS）：/usr/bin/python3 rviz_home_pub.py <od>（讀 <od>/plan.json）"""
import json, sys, time
from pathlib import Path
import numpy as np
import rclpy
from sensor_msgs.msg import JointState
J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
p = json.loads((Path(sys.argv[1]) / "plan.json").read_text())
P = np.array(p["points"], float); T = np.array(p["times"], float)
frames = [[float(np.interp(t, T, P[:, j])) for j in range(6)] for t in np.arange(0, T[-1] + 1e-9, 0.1)]; frames += [frames[-1]] * 10
rclpy.init(); nd = rclpy.create_node("r8c_home_pub"); pj = nd.create_publisher(JointState, "/joint_states", 10)
print(f"[rviz_home_pub] 影格 {len(frames)}", flush=True); i = 0
while rclpy.ok():
    js = JointState(); js.header.stamp = nd.get_clock().now().to_msg(); js.name = J + ["finger_joint"]
    js.position = [float(x) for x in np.radians(frames[i % len(frames)])] + [0.0]; pj.publish(js); i += 1
    rclpy.spin_once(nd, timeout_sec=0.0); time.sleep(0.1)
