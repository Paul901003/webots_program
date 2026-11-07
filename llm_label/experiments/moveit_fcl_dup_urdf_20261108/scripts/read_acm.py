#!/usr/bin/python3.12
"""讀 move_group 目前 ACM，印出指定兩名稱的 entry 與 default entry。用法：read_acm.py A B"""
import sys, rclpy
from moveit_msgs.srv import GetPlanningScene
from moveit_msgs.msg import PlanningSceneComponents
a, b = sys.argv[1], sys.argv[2]
rclpy.init(); n = rclpy.create_node("read_acm"); c = n.create_client(GetPlanningScene, "/get_planning_scene"); c.wait_for_service(timeout_sec=10)
r = GetPlanningScene.Request(); r.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
f = c.call_async(r); rclpy.spin_until_future_complete(n, f); s = f.result().scene
m = s.allowed_collision_matrix; N = list(m.entry_names)
print("entry_names 數", len(N), "含", a, a in N, "含", b, b in N)
if a in N and b in N:
    print(f"ACM[{a}][{b}]=", m.entry_values[N.index(a)].enabled[N.index(b)], f" ACM[{b}][{a}]=", m.entry_values[N.index(b)].enabled[N.index(a)])
print("default_entry_names", list(m.default_entry_names)[:10], "values", list(m.default_entry_values)[:10])
print("scene 內 attached objects", [x.object.id for x in s.robot_state.attached_collision_objects])
rclpy.shutdown()
