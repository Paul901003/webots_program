#!/usr/bin/python3.12
"""moveit_faithful_server.py — 常駐子行程：MoveIt 場景忠實呈現（物體用 GT 網格、可附著物體、可指定夾爪角度）的檢查與規劃

使用者 2026-10-21 確認（規格三）：MoveIt 場景要忠實呈現；物體用 GT 網格；夾取後物體附著於夾爪；
  抬起時夾爪角度 = 依物體寬度算出的合爪角；另加「合爪過程」檢查（夾爪 ↔ 桌面不允許接觸）。
與 moveit_validity_server.py / moveit_plan_worker.py 的差別（舊兩支不改）：物體是三角網格（非 AABB 方塊）、
  狀態可帶 finger_joint 值與附著物體、ACM 可加額外允許對。
已查證（MoveIt jazzy moveit_core/collision_detection_bullet/src/collision_env_bullet.cpp）：
  Bullet 對 world 物體與機器人連桿的 MESH 一律轉 CONVEX_HULL；附著物體用 USE_SHAPE_TYPE（三角網格原樣）。

需求：move_group 已啟動（例：llm_label/moveit/planning_camfix_launch.py）、shell 已 source ROS2、python3.12。
協定：stdin 一行一個 JSON 指令，stdout 一行一個 JSON 回覆；啟動完成印 "READY"。
  {"cmd":"scene", "objects":[{"id","vertices":[[x,y,z]...],"faces":[[i,j,k]...]}], "remove":[id...]}
      → frame "world"（= 手臂底座，同 planning bridge）；先 REMOVE 列出且目前存在者，再 ADD 網格。回 {"ok","world":[ids]}
  {"cmd":"acm", "extra":[[a,b],...]}
      → 讀出啟動時保存的基準 ACM（move_group 原本那份），加上「table_link ↔ 目前場景每個物體」與 extra 各對（雙向），整份送回。
        （is_diff 只送部分條目會取代整個 ACM，2026-10-21 已實測，故每次整份重建。）回 {"ok"}
  {"cmd":"check", "states":[{"q":[6 deg], "finger":rad, "attached":[att...]}]}
      → GetStateValidity（group ur5e_arm）；robot_state.is_diff=False，只給 6 手臂關節 + finger_joint（mimic 關節由 MoveIt 依 finger_joint 算）；
        att = {"id","link","vertices"(link 座標),"faces","touch_links":[...]}，放在 robot_state.attached_collision_objects。
        回 {"results":[{"valid","contacts":[[b1,b2,depth]...]}]}
  {"cmd":"fk", "q":[6 deg], "finger":rad, "links":[...]} → {"ok","poses":{link:[x,y,z,qx,qy,qz,qw]}}
  {"cmd":"plan_joint", "start":state, "goal_deg":[6], "planning_time":10, "attempts":10}
      → /plan_kinematic_path（目標關節容差 0.001 rad、速度/加速度 0.2）→ {"ok","error_code","points":[[6 deg]],"times"}
  {"cmd":"cartesian", "start":state, "link":"tool0", "waypoints":[[x,y,z,qx,qy,qz,qw]], "eef_step":0.01}
      → /compute_cartesian_path（avoid_collisions、jump_threshold 0）→ {"ok"(fraction>0.999),"error_code","fraction","points","times"}
  state = {"q":[6 deg], "finger":rad, "attached":[att...]}（同 check）
"""
import json
import math
import sys

import rclpy
from geometry_msgs.msg import Point, Pose
from moveit_msgs.msg import (AllowedCollisionEntry, AllowedCollisionMatrix, AttachedCollisionObject, CollisionObject,
                             Constraints, JointConstraint, MotionPlanRequest, PlanningScene, PlanningSceneComponents,
                             RobotState)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetMotionPlan, GetPlanningScene, GetPositionFK, GetStateValidity
from sensor_msgs.msg import JointState
from shape_msgs.msg import Mesh, MeshTriangle

ARM = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
FINGER = "finger_joint"
GROUP, TABLE = "ur5e_arm", "table_link"


def mesh_msg(vertices, faces):
    m = Mesh()
    m.vertices = [Point(x=float(v[0]), y=float(v[1]), z=float(v[2])) for v in vertices]
    m.triangles = [MeshTriangle(vertex_indices=[int(f[0]), int(f[1]), int(f[2])]) for f in faces]
    return m


def main():
    rclpy.init()
    n = rclpy.create_node("llm_label_faithful_server")
    cl = dict(apply=n.create_client(ApplyPlanningScene, "/apply_planning_scene"),
              get=n.create_client(GetPlanningScene, "/get_planning_scene"),
              valid=n.create_client(GetStateValidity, "/check_state_validity"),
              plan=n.create_client(GetMotionPlan, "/plan_kinematic_path"),
              cart=n.create_client(GetCartesianPath, "/compute_cartesian_path"),
              fk=n.create_client(GetPositionFK, "/compute_fk"))
    for c in cl.values():
        if not c.wait_for_service(timeout_sec=30):
            print(json.dumps({"error": f"service {c.srv_name} not available"}), flush=True); return

    def call(c, r, timeout=60.0):
        f = c.call_async(r); rclpy.spin_until_future_complete(n, f, timeout_sec=timeout)
        if f.result() is None:
            raise RuntimeError(f"timeout {c.srv_name}")
        return f.result()

    def world_ids():
        r = GetPlanningScene.Request(); r.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        return [o.id for o in call(cl["get"], r).scene.world.collision_objects]

    def get_acm():
        r = GetPlanningScene.Request(); r.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        return call(cl["get"], r).scene.allowed_collision_matrix

    # 基準 ACM：啟動時 move_group 的那份，去掉本服務會管理的物體條目（O*）與 table↔物體 允許對
    a0 = get_acm()
    names0 = list(a0.entry_names)
    base_allow = {(names0[i], names0[j]) for i in range(len(names0)) for j in range(len(names0)) if a0.entry_values[i].enabled[j]}
    is_obj = lambda x: x.startswith("O") and x[1:].isdigit()
    base_names = [x for x in names0 if not is_obj(x)]
    base_allow = {(x, y) for x, y in base_allow if not is_obj(x) and not is_obj(y)}
    base_default = (list(a0.default_entry_names), list(a0.default_entry_values))

    def robot_state(st):
        rs = RobotState(); rs.is_diff = False
        rs.joint_state.name = ARM + [FINGER]
        rs.joint_state.position = [math.radians(v) for v in st["q"]] + [float(st.get("finger", 0.0))]
        for at in st.get("attached", []):
            a = AttachedCollisionObject(); a.link_name = at["link"]; a.touch_links = list(at["touch_links"])
            co = CollisionObject(); co.id = at["id"]; co.header.frame_id = at["link"]; co.operation = CollisionObject.ADD
            co.meshes = [mesh_msg(at["vertices"], at["faces"])]; p = Pose(); p.orientation.w = 1.0; co.mesh_poses = [p]
            a.object = co; rs.attached_collision_objects.append(a)
        return rs

    def traj(jt):
        idx = [list(jt.joint_names).index(j) for j in ARM]
        return ([[math.degrees(p.positions[i]) for i in idx] for p in jt.points],
                [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in jt.points])

    print("READY", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        d = json.loads(line); cmd = d["cmd"]
        try:
            if cmd == "scene":
                cur = set(world_ids())
                sc = PlanningScene(); sc.is_diff = True
                for rid in d.get("remove", []):
                    if rid in cur:
                        co = CollisionObject(); co.id = rid; co.header.frame_id = "world"; co.operation = CollisionObject.REMOVE
                        sc.world.collision_objects.append(co)
                for o in d.get("objects", []):
                    co = CollisionObject(); co.id = o["id"]; co.header.frame_id = "world"; co.operation = CollisionObject.ADD
                    co.meshes = [mesh_msg(o["vertices"], o["faces"])]; p = Pose(); p.orientation.w = 1.0; co.mesh_poses = [p]
                    sc.world.collision_objects.append(co)
                ok = bool(call(cl["apply"], ApplyPlanningScene.Request(scene=sc)).success)
                res = dict(ok=ok, world=sorted(world_ids()))
            elif cmd == "acm":
                present = [x for x in world_ids() if is_obj(x)]
                extra = [tuple(p) for p in d.get("extra", [])]
                names = list(base_names)
                for x in [TABLE] + sorted(set(present) | {e for p in extra for e in p}):
                    if x not in names:
                        names.append(x)
                allow = set(base_allow)
                for o in present:
                    allow |= {(TABLE, o), (o, TABLE)}
                for x, y in extra:
                    allow |= {(x, y), (y, x)}
                m = AllowedCollisionMatrix(); m.entry_names = names
                m.entry_values = [AllowedCollisionEntry(enabled=[(x, y) in allow for y in names]) for x in names]
                m.default_entry_names, m.default_entry_values = base_default
                sc = PlanningScene(); sc.is_diff = True; sc.allowed_collision_matrix = m
                res = dict(ok=bool(call(cl["apply"], ApplyPlanningScene.Request(scene=sc)).success))
            elif cmd == "check":
                out = []
                for st in d["states"]:
                    r = GetStateValidity.Request(); r.robot_state = robot_state(st); r.group_name = GROUP
                    v = call(cl["valid"], r)
                    out.append(dict(valid=bool(v.valid),
                                    contacts=[[c.contact_body_1, c.contact_body_2, round(float(c.depth), 4)] for c in v.contacts]))
                res = dict(results=out)
            elif cmd == "fk":
                r = GetPositionFK.Request(); r.header.frame_id = "world"; r.fk_link_names = list(d["links"])
                r.robot_state = robot_state(d); v = call(cl["fk"], r)
                res = dict(ok=v.error_code.val == 1, poses={nm: [ps.pose.position.x, ps.pose.position.y, ps.pose.position.z,
                                                                ps.pose.orientation.x, ps.pose.orientation.y,
                                                                ps.pose.orientation.z, ps.pose.orientation.w]
                                                           for nm, ps in zip(v.fk_link_names, v.pose_stamped)})
            elif cmd == "plan_joint":
                mpr = MotionPlanRequest(); mpr.group_name = GROUP
                mpr.num_planning_attempts = int(d.get("attempts", 10)); mpr.allowed_planning_time = float(d.get("planning_time", 10))
                mpr.max_velocity_scaling_factor = 0.2; mpr.max_acceleration_scaling_factor = 0.2
                mpr.start_state = robot_state(d["start"])
                c = Constraints()
                for j, v in zip(ARM, d["goal_deg"]):
                    jc = JointConstraint(); jc.joint_name = j; jc.position = math.radians(v)
                    jc.tolerance_above = jc.tolerance_below = 0.001; jc.weight = 1.0; c.joint_constraints.append(jc)
                mpr.goal_constraints = [c]
                r = call(cl["plan"], GetMotionPlan.Request(motion_plan_request=mpr), timeout=mpr.allowed_planning_time + 30)
                code = r.motion_plan_response.error_code.val
                pts, ts = traj(r.motion_plan_response.trajectory.joint_trajectory) if code == 1 else ([], [])
                res = dict(ok=code == 1, error_code=code, points=pts, times=ts, planning_time=r.motion_plan_response.planning_time)
            elif cmd == "cartesian":
                r = GetCartesianPath.Request(); r.header.frame_id = "world"; r.group_name = GROUP; r.link_name = d["link"]
                r.start_state = robot_state(d["start"]); r.max_step = float(d.get("eef_step", 0.01))
                r.jump_threshold = 0.0; r.avoid_collisions = True
                for w in d["waypoints"]:
                    ps = Pose(); ps.position.x, ps.position.y, ps.position.z = w[:3]
                    ps.orientation.x, ps.orientation.y, ps.orientation.z, ps.orientation.w = w[3:]
                    r.waypoints.append(ps)
                v = call(cl["cart"], r)
                pts, ts = traj(v.solution.joint_trajectory)
                res = dict(ok=v.error_code.val == 1 and v.fraction > 0.999, error_code=v.error_code.val, fraction=v.fraction,
                           points=pts, times=ts)
            else:
                res = dict(error=f"unknown cmd {cmd}")
        except Exception as e:                       # 回報給呼叫端（呼叫端 raise），不靜默
            res = dict(error=f"{type(e).__name__}: {e}")
        print(json.dumps(res), flush=True)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
