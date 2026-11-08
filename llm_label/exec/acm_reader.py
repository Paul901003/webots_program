#!/usr/bin/python3.12
"""acm_reader.py — 常駐子行程：每收到一行就讀 move_group 目前的 ACM 與 world 物體名，回一行 JSON。
供 faithful_v2 的驗證腳本（RESULT §10 scripts/v2_tests.py 等）讀 ACM；最初為已證實無效的 faithful_acm_verified（現存 RESULT scripts/）而寫。背景見
llm_label/experiments/moveit_fcl_dup_urdf_20261108/RESULT.md §9–§10。不改場景，只讀。
回傳：{"names":[...], "enabled":[[bool,...],...], "world":[...]}"""
import json, sys
import rclpy
from moveit_msgs.srv import GetPlanningScene
from moveit_msgs.msg import PlanningSceneComponents

rclpy.init(); n = rclpy.create_node("acm_reader"); c = n.create_client(GetPlanningScene, "/get_planning_scene")
if not c.wait_for_service(timeout_sec=30):
    print(json.dumps({"error": "/get_planning_scene not available"}), flush=True); sys.exit(1)
print("READY", flush=True)
for line in sys.stdin:
    if not line.strip():
        continue
    r = GetPlanningScene.Request()
    r.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX | PlanningSceneComponents.WORLD_OBJECT_NAMES
    f = c.call_async(r); rclpy.spin_until_future_complete(n, f, timeout_sec=30)
    if f.result() is None:
        print(json.dumps({"error": "timeout /get_planning_scene"}), flush=True); continue
    s = f.result().scene; m = s.allowed_collision_matrix
    print(json.dumps(dict(names=list(m.entry_names), enabled=[list(map(bool, e.enabled)) for e in m.entry_values],
                          world=[o.id for o in s.world.collision_objects])), flush=True)
rclpy.shutdown()
