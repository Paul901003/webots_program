#!/usr/bin/python3.12
"""diag_moveit_fk.py — 診斷：以 MoveIt /compute_fk 取 tool0、robotiq_140_base_link、左右 inner_finger_pad、camera_link 位姿（frame world = 手臂底座）。
需已啟動 planning_bridge_launch 並 source ROS2。用法：diag_moveit_fk.py '[["名稱", [6 個關節角 deg]], ...]' → stdout 一行 JSON。只印不存。
"""
import sys, json, math, rclpy
from moveit_msgs.srv import GetPositionFK
from moveit_msgs.msg import RobotState
from sensor_msgs.msg import JointState
J=["shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint","wrist_2_joint","wrist_3_joint"]
LINKS=["tool0","robotiq_140_base_link","left_inner_finger_pad","right_inner_finger_pad","camera_link"]
rclpy.init(); n=rclpy.create_node("diag_fk"); c=n.create_client(GetPositionFK,"/compute_fk")
assert c.wait_for_service(timeout_sec=10)
out={}
for name,q in json.loads(sys.argv[1]):
    req=GetPositionFK.Request(); req.header.frame_id="world"; req.fk_link_names=LINKS
    rs=RobotState(); js=JointState(); js.name=J; js.position=[math.radians(v) for v in q]; rs.joint_state=js; req.robot_state=rs
    f=c.call_async(req); rclpy.spin_until_future_complete(n,f,timeout_sec=10); r=f.result()
    out[name]={l:[p.pose.position.x,p.pose.position.y,p.pose.position.z,p.pose.orientation.x,p.pose.orientation.y,p.pose.orientation.z,p.pose.orientation.w] for l,p in zip(r.fk_link_names,r.pose_stamped)}
print(json.dumps(out)); rclpy.shutdown()
