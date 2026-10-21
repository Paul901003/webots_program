#!/usr/bin/python3.12
"""moveit_plan_worker.py — 一次性子行程：stdin 讀一個 JSON 請求，依序呼叫 MoveIt 服務，stdout 印一個 JSON 結果

需求：move_group 已啟動（例：llm_label/moveit/planning_camfix_launch.py）、shell 已 source ROS2、python3.12。
請求：{"steps": [ {...}, ... ]}，每步之一：
  {"op":"scene", "objects":[{"id","size":[3],"position":[3]}], "remove":[id...], "allow_table":true}
      → 先 REMOVE 列出且目前存在的 id，再 ADD 方塊（frame "world"）；allow_table 時讀出完整 ACM，
        設 table_link ↔ 目前場景每個物體為允許接觸（並刪除已移除物體的條目）後整份送回（只送部分條目會取代整個 ACM，已實測）。
  {"op":"plan_joint", "start_deg":[6], "goal_deg":[6], "planning_time":10, "attempts":10}
      → /plan_kinematic_path（group ur5e_arm；起點 12 關節全指定、夾爪 0；目標關節容差 0.001 rad）
  {"op":"fk", "joint_deg":[6], "link":"tool0"} → /compute_fk
  {"op":"cartesian", "start_deg":[6] 或 "start_from_prev":true（用上一個規劃結果的最後一點）, "link":"tool0", "waypoints":[[x,y,z,qx,qy,qz,qw],...], "eef_step":0.01}
      → /compute_cartesian_path（avoid_collisions=True；jump_threshold 0）
結果：{"results":[...]}，plan_joint/cartesian 回 {"ok", "error_code", "fraction"(cartesian), "points":[[6 deg]...], "times":[s...]}
"""
import json
import math
import sys

import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import (AllowedCollisionEntry, AllowedCollisionMatrix, CollisionObject, Constraints, JointConstraint,
                             MotionPlanRequest, PlanningScene, PlanningSceneComponents, RobotState)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetMotionPlan, GetPlanningScene, GetPositionFK
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

ARM = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
GRIP = ["finger_joint", "left_inner_knuckle_joint", "left_inner_finger_joint",
        "right_outer_knuckle_joint", "right_inner_knuckle_joint", "right_inner_finger_joint"]
GROUP, TABLE = "ur5e_arm", "table_link"


def main():
    req = json.loads(sys.stdin.read())
    rclpy.init(); n = rclpy.create_node("llm_label_plan_worker")
    cl = dict(apply=n.create_client(ApplyPlanningScene, "/apply_planning_scene"),
              get=n.create_client(GetPlanningScene, "/get_planning_scene"),
              plan=n.create_client(GetMotionPlan, "/plan_kinematic_path"),
              cart=n.create_client(GetCartesianPath, "/compute_cartesian_path"),
              fk=n.create_client(GetPositionFK, "/compute_fk"))
    for c in cl.values():
        if not c.wait_for_service(timeout_sec=20):
            print(json.dumps({"error": f"service {c.srv_name} not available"})); return

    def call(c, r, timeout=60.0):
        f = c.call_async(r); rclpy.spin_until_future_complete(n, f, timeout_sec=timeout)
        if f.result() is None:
            raise RuntimeError(f"timeout {c.srv_name}")
        return f.result()

    def state(deg):
        rs = RobotState(); rs.is_diff = False
        rs.joint_state.name = ARM + GRIP
        rs.joint_state.position = [math.radians(v) for v in deg] + [0.0] * len(GRIP)
        return rs

    def world_ids():
        r = GetPlanningScene.Request(); r.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        return [o.id for o in call(cl["get"], r).scene.world.collision_objects]

    def traj(jt):
        idx = [list(jt.joint_names).index(j) for j in ARM]
        pts = [[math.degrees(p.positions[i]) for i in idx] for p in jt.points]
        ts = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in jt.points]
        return pts, ts

    out, last_pts = [], None                     # last_pts：上一個 plan_joint/cartesian 的路徑點（start_from_prev 用）
    for st in req["steps"]:
        op = st["op"]
        if op == "scene":
            cur = set(world_ids())
            sc = PlanningScene(); sc.is_diff = True
            for rid in st.get("remove", []):
                if rid in cur:
                    co = CollisionObject(); co.id = rid; co.header.frame_id = "world"; co.operation = CollisionObject.REMOVE
                    sc.world.collision_objects.append(co)
            for o in st.get("objects", []):
                co = CollisionObject(); co.id = o["id"]; co.header.frame_id = "world"; co.operation = CollisionObject.ADD
                p = SolidPrimitive(); p.type = SolidPrimitive.BOX; p.dimensions = [float(v) for v in o["size"]]
                ps = Pose(); ps.position.x, ps.position.y, ps.position.z = [float(v) for v in o["position"]]; ps.orientation.w = 1.0
                co.primitives = [p]; co.primitive_poses = [ps]; sc.world.collision_objects.append(co)
            ok = bool(call(cl["apply"], ApplyPlanningScene.Request(scene=sc)).success)
            present = set(world_ids())
            if st.get("allow_table"):
                r = GetPlanningScene.Request(); r.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
                a = call(cl["get"], r).scene.allowed_collision_matrix
                names = list(a.entry_names)
                allow = {(names[i], names[j]) for i in range(len(names)) for j in range(len(names)) if a.entry_values[i].enabled[j]}
                gone = (cur | set(st.get("remove", []))) - present
                names = [x for x in names if x not in gone]
                for x in [TABLE] + sorted(present):
                    if x not in names:
                        names.append(x)
                for o in present:
                    allow |= {(TABLE, o), (o, TABLE)}
                m = AllowedCollisionMatrix(); m.entry_names = names
                m.entry_values = [AllowedCollisionEntry(enabled=[(x, y) in allow for y in names]) for x in names]
                m.default_entry_names = list(a.default_entry_names); m.default_entry_values = list(a.default_entry_values)
                sc2 = PlanningScene(); sc2.is_diff = True; sc2.allowed_collision_matrix = m
                ok = ok and bool(call(cl["apply"], ApplyPlanningScene.Request(scene=sc2)).success)
            out.append(dict(op=op, ok=ok, world=sorted(present)))
        elif op == "plan_joint":
            mpr = MotionPlanRequest(); mpr.group_name = GROUP
            mpr.num_planning_attempts = int(st.get("attempts", 10)); mpr.allowed_planning_time = float(st.get("planning_time", 10))
            mpr.max_velocity_scaling_factor = 0.2; mpr.max_acceleration_scaling_factor = 0.2
            mpr.start_state = state(st["start_deg"])
            c = Constraints()
            for j, v in zip(ARM, st["goal_deg"]):
                jc = JointConstraint(); jc.joint_name = j; jc.position = math.radians(v)
                jc.tolerance_above = jc.tolerance_below = 0.001; jc.weight = 1.0; c.joint_constraints.append(jc)
            mpr.goal_constraints = [c]
            r = call(cl["plan"], GetMotionPlan.Request(motion_plan_request=mpr), timeout=mpr.allowed_planning_time + 30)
            code = r.motion_plan_response.error_code.val
            pts, ts = traj(r.motion_plan_response.trajectory.joint_trajectory) if code == 1 else ([], [])
            last_pts = pts if pts else last_pts
            out.append(dict(op=op, ok=code == 1, error_code=code, points=pts, times=ts,
                            planning_time=r.motion_plan_response.planning_time))
        elif op == "fk":
            r = GetPositionFK.Request(); r.header.frame_id = "world"; r.fk_link_names = [st["link"]]
            r.robot_state = state(st["joint_deg"]); res = call(cl["fk"], r)
            p = res.pose_stamped[0].pose
            out.append(dict(op=op, ok=res.error_code.val == 1,
                            pose=[p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]))
        elif op == "cartesian":
            r = GetCartesianPath.Request(); r.header.frame_id = "world"; r.group_name = GROUP; r.link_name = st["link"]
            r.start_state = state(last_pts[-1] if st.get("start_from_prev") else st["start_deg"]); r.max_step = float(st.get("eef_step", 0.01))
            r.jump_threshold = 0.0; r.avoid_collisions = True
            for w in st["waypoints"]:
                ps = Pose(); ps.position.x, ps.position.y, ps.position.z = w[:3]
                ps.orientation.x, ps.orientation.y, ps.orientation.z, ps.orientation.w = w[3:]
                r.waypoints.append(ps)
            res = call(cl["cart"], r)
            pts, ts = traj(res.solution.joint_trajectory)
            last_pts = pts if pts else last_pts
            out.append(dict(op=op, ok=res.error_code.val == 1 and res.fraction > 0.999, error_code=res.error_code.val,
                            fraction=res.fraction, points=pts, times=ts))
        else:
            out.append(dict(op=op, ok=False, error="unknown op"))
    print(json.dumps({"results": out}))
    rclpy.shutdown()


if __name__ == "__main__":
    main()
