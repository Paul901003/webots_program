#!/usr/bin/python3
"""ros2_arm_check.py — Webots＋ROS2 驗證 1：手臂跟得準不準（使用者 2026-11-11「a」）。
經 /ur5e/arm_controller/follow_joint_trajectory 送軌跡（HOME → 預備點 → HOME，各段 5 s），到位後比對 /ur5e/joint_states 與目標，
斷言各軸誤差 < 0.5°。只讀不寫。需 llm_label/ros2/grasp_webots_launch.py 在跑（ROS_DOMAIN_ID 相同、PYENV_VERSION=system）。
"""
import math, sys, time
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from sensor_msgs.msg import JointState
from builtin_interfaces.msg import Duration

J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
HOME = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
PREP = [-10.7, -50.8, 47.6, -101.6, -87.7, -8.7]      # llm_label_gripper_test DEFAULT_POSES 的 O1_prep


class N(Node):
    def __init__(self):
        super().__init__("arm_check")
        self.js = None
        self.create_subscription(JointState, "/ur5e/joint_states", lambda m: setattr(self, "js", m), 10)
        self.ac = ActionClient(self, FollowJointTrajectory, "/ur5e/arm_controller/follow_joint_trajectory")

    def go(self, q_deg, sec=5.0):
        g = FollowJointTrajectory.Goal(); g.trajectory.joint_names = J
        p = JointTrajectoryPoint(); p.positions = [math.radians(v) for v in q_deg]; p.time_from_start = Duration(sec=int(sec), nanosec=int((sec % 1) * 1e9))
        g.trajectory.points = [p]
        f = self.ac.send_goal_async(g); rclpy.spin_until_future_complete(self, f, timeout_sec=30)
        h = f.result()
        if h is None or not h.accepted:
            raise RuntimeError("軌跡未被接受")
        r = h.get_result_async(); rclpy.spin_until_future_complete(self, r, timeout_sec=60)
        t0 = time.time()
        while time.time() - t0 < 1.0:
            rclpy.spin_once(self, timeout_sec=0.1)
        idx = {n: i for i, n in enumerate(self.js.name)}
        err = [abs(math.degrees(self.js.position[idx[j]]) - v) for j, v in zip(J, q_deg)]
        return r.result().result.error_code, max(err), err


rclpy.init(); n = N()
if not n.ac.wait_for_server(timeout_sec=20):
    sys.exit("找不到 follow_joint_trajectory action")
for name, q in (("HOME", HOME), ("PREP", PREP), ("HOME", HOME)):
    code, mx, err = n.go(q)
    print(f"{name}: error_code={code} 最大誤差 {mx:.3f}° 各軸 {[round(e, 3) for e in err]}", flush=True)
    if mx >= 0.5:
        sys.exit(f"{name} 誤差 {mx:.3f}° ≥ 0.5°")
print("驗證1 通過")
rclpy.shutdown()
