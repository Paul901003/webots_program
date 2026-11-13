#!/usr/bin/python3
"""ros2_gripper_check.py — Webots＋ROS2 驗證 2：夾爪開合（使用者 2026-11-11「a」）。經 /ur5e/gripper_controller/follow_joint_trajectory
送合起 0.7 rad（proto maxPosition，同 llm_label_traj_viewer CLOSE_POS）→ 張開 0.0，各 2 s，讀 /ur5e/joint_states 左右手指角度。
判定：張開後兩指 < 0.01 rad（2026-10-21 llm_label_gripper_test：selfCollision FALSE 張開到 0 rad、指墊淨寬 0.1285 m；TRUE 時卡在 0.317）；
  合起（無物體）後兩指 > 0.65 rad。只讀。
"""
import sys, time
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from sensor_msgs.msg import JointState
from builtin_interfaces.msg import Duration

G = ["ROBOTIQ 2F-140 Gripper::left finger joint", "ROBOTIQ 2F-140 Gripper::right finger joint"]


class N(Node):
    def __init__(self):
        super().__init__("gripper_check"); self.js = None
        self.create_subscription(JointState, "/ur5e/joint_states", lambda m: setattr(self, "js", m), 10)
        self.ac = ActionClient(self, FollowJointTrajectory, "/ur5e/gripper_controller/follow_joint_trajectory")

    def set(self, v, sec=2):
        g = FollowJointTrajectory.Goal(); g.trajectory.joint_names = G
        p = JointTrajectoryPoint(); p.positions = [v, v]; p.time_from_start = Duration(sec=sec); g.trajectory.points = [p]
        f = self.ac.send_goal_async(g); rclpy.spin_until_future_complete(self, f, timeout_sec=30)
        r = f.result().get_result_async(); rclpy.spin_until_future_complete(self, r, timeout_sec=30)
        t0 = time.time()
        while time.time() - t0 < 1.0:
            rclpy.spin_once(self, timeout_sec=0.1)
        idx = {n: i for i, n in enumerate(self.js.name)}
        return r.result().result.error_code, [round(self.js.position[idx[j]], 4) for j in G]


rclpy.init(); n = N()
if not n.ac.wait_for_server(timeout_sec=20):
    sys.exit("找不到夾爪 action")
c = n.set(0.7); print("合起 0.7：error_code", c[0], "左右手指", c[1], flush=True)
o = n.set(0.0); print("張開 0.0：error_code", o[0], "左右手指", o[1], flush=True)
ok = min(c[1]) > 0.65 and max(o[1]) < 0.01
print("驗證2 通過" if ok else "驗證2 未通過"); rclpy.shutdown(); sys.exit(0 if ok else 1)
