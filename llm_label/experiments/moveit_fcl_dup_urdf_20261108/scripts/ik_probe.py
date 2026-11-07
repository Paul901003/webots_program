#!/usr/bin/python3.12
"""/compute_ik 探測：stdin JSON {q(deg), finger, target[x,y,z,qx,qy,qz,qw](world=底座), attached[...] , timeout, avoid}；印 error_code。"""
import sys, json, math, rclpy
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import RobotState, AttachedCollisionObject, CollisionObject
from geometry_msgs.msg import PoseStamped, Pose
from moveit_faithful_server import ARM, FINGER, mesh_msg
d = json.loads(sys.stdin.read())
rclpy.init(); n = rclpy.create_node("ik_probe"); c = n.create_client(GetPositionIK, "/compute_ik"); c.wait_for_service(timeout_sec=10)
out = []
for avoid in (False, True):
    for tmo in (0.05, 1.0):
        rs = RobotState(); rs.is_diff = False; rs.joint_state.name = ARM + [FINGER]
        rs.joint_state.position = [math.radians(v) for v in d["q"]] + [d["finger"]]
        for at in d["attached"]:
            a = AttachedCollisionObject(); a.link_name = at["link"]; a.touch_links = list(at["touch_links"])
            co = CollisionObject(); co.id = at["id"]; co.header.frame_id = at["link"]; co.operation = CollisionObject.ADD
            co.meshes = [mesh_msg(at["vertices"], at["faces"])]; p = Pose(); p.orientation.w = 1.0; co.mesh_poses = [p]
            a.object = co; rs.attached_collision_objects.append(a)
        r = GetPositionIK.Request(); r.ik_request.group_name = "ur5e_arm"; r.ik_request.robot_state = rs; r.ik_request.avoid_collisions = avoid
        r.ik_request.ik_link_name = "tool0"; ps = PoseStamped(); ps.header.frame_id = "world"; t = d["target"]
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = t[:3]
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = t[3:]
        r.ik_request.pose_stamped = ps; r.ik_request.timeout.sec = int(tmo); r.ik_request.timeout.nanosec = int((tmo - int(tmo)) * 1e9)
        f = c.call_async(r); rclpy.spin_until_future_complete(n, f, timeout_sec=10); v = f.result()
        sol = None
        if v.error_code.val == 1:
            js = v.solution.joint_state; sol = [round(math.degrees(js.position[list(js.name).index(j)]), 2) for j in ARM]
        out.append(dict(avoid=avoid, timeout=tmo, code=v.error_code.val, sol=sol))
print(json.dumps(out)); rclpy.shutdown()
