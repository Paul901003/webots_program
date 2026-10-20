#!/usr/bin/python3.12
# diag_validity_full.py — 診斷：同一姿態分別「只給手臂 6 關節」與「另給夾爪關節=0」呼叫 /check_state_validity，比較判定。只印不存。
import sys, json, math, subprocess, rclpy, xml.etree.ElementTree as ET
from moveit_msgs.srv import GetStateValidity
from moveit_msgs.msg import RobotState
from sensor_msgs.msg import JointState
s=subprocess.run(["ros2","param","get","/move_group","robot_description"],capture_output=True,text=True).stdout; s=s[s.index("<?xml"):]
root=ET.fromstring(s.encode())
movable=[(j.get("name"), j.find("mimic") is not None) for j in root.findall("joint") if j.get("type") in ("revolute","continuous","prismatic")]
ARM=["shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint","wrist_2_joint","wrist_3_joint"]
extra=[n for n,mim in movable if n not in ARM]
print("非手臂可動關節:", movable[6:], file=sys.stderr)
rclpy.init(); n=rclpy.create_node("diag_vfull"); c=n.create_client(GetStateValidity,"/check_state_validity"); c.wait_for_service(timeout_sec=10)
for name,q in json.loads(sys.argv[1]):
  for mode in ("arm_only","arm+gripper0"):
    names=list(ARM); pos=[math.radians(v) for v in q]
    if mode=="arm+gripper0": names+=extra; pos+=[0.0]*len(extra)
    js=JointState(); js.name=names; js.position=pos
    rs=RobotState(); rs.joint_state=js; req=GetStateValidity.Request(); req.robot_state=rs; req.group_name="ur5e_arm"
    f=c.call_async(req); rclpy.spin_until_future_complete(n,f,timeout_sec=10); r=f.result()
    print(name, mode, "valid=", r.valid, [(x.contact_body_1,x.contact_body_2,round(x.depth,4)) for x in r.contacts][:4], flush=True)
rclpy.shutdown()
