#!/usr/bin/python3.12
"""diag_check_validity.py — 診斷：以 MoveIt /check_state_validity（group ur5e_arm）查關節角的碰撞接觸對。
需已啟動 planning_bridge_launch 並 source ROS2。用法：diag_check_validity.py '[["名稱", [6 個關節角 deg]], ...]'
只印出，不存檔。group 必須用 ur5e_arm（SRDF）；用不存在的 group 名會回報錯誤接觸（2026-10-12 實測）。
"""
# 診斷用（不存結果）：以 MoveIt /check_state_validity 查指定關節角的碰撞接觸對
import sys, json, math, rclpy
from moveit_msgs.srv import GetStateValidity
from moveit_msgs.msg import RobotState
from sensor_msgs.msg import JointState
J = ["shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint","wrist_2_joint","wrist_3_joint"]
rclpy.init(); n = rclpy.create_node("diag_validity")
c = n.create_client(GetStateValidity, "/check_state_validity")
if not c.wait_for_service(timeout_sec=10): print("no service"); sys.exit(1)
for name, q in json.loads(sys.argv[1]):
    req = GetStateValidity.Request(); rs = RobotState(); js = JointState()
    js.name = J; js.position = [math.radians(v) for v in q]; rs.joint_state = js
    req.robot_state = rs; req.group_name = "ur5e_arm"
    f = c.call_async(req); rclpy.spin_until_future_complete(n, f, timeout_sec=10)
    r = f.result()
    print(name, "valid=", r.valid, [(x.contact_body_1, x.contact_body_2, round(x.depth, 4)) for x in r.contacts][:6], flush=True)
rclpy.shutdown()
