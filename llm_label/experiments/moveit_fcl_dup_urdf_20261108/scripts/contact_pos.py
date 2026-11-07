import sys, json, math, rclpy
from moveit_msgs.srv import GetStateValidity, GetPositionFK
from moveit_msgs.msg import RobotState
J = ["shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint","wrist_2_joint","wrist_3_joint"]
q = [-9.55632904201025, -24.062469624756172, 11.467926851992992, -77.40545727396714, -89.99999999476383, -37.14771436810019]
rclpy.init(); n = rclpy.create_node("diag_contact_pos")
c = n.create_client(GetStateValidity, "/check_state_validity"); fk = n.create_client(GetPositionFK, "/compute_fk")
c.wait_for_service(timeout_sec=10); fk.wait_for_service(timeout_sec=10)
rs = RobotState(); rs.joint_state.name = J + ["finger_joint"]; rs.joint_state.position = [math.radians(v) for v in q] + [0.0]
req = GetStateValidity.Request(); req.robot_state = rs; req.group_name = "ur5e_arm"
f = c.call_async(req); rclpy.spin_until_future_complete(n, f); r = f.result()
for x in r.contacts:
    print(x.contact_body_1, x.contact_body_2, "depth", round(x.depth, 4), "pos", [round(v, 3) for v in (x.position.x, x.position.y, x.position.z)])
fr = GetPositionFK.Request(); fr.header.frame_id = "world"; fr.fk_link_names = ["forearm_link", "wrist_1_link", "right_inner_finger", "right_inner_finger_pad", "robotiq_140_base_link"]; fr.robot_state = rs
f = fk.call_async(fr); rclpy.spin_until_future_complete(n, f)
for nm, ps in zip(f.result().fk_link_names, f.result().pose_stamped):
    print("FK", nm, [round(v, 3) for v in (ps.pose.position.x, ps.pose.position.y, ps.pose.position.z)])
rclpy.shutdown()
