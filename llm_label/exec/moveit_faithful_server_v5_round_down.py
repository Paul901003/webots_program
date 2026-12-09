#!/usr/bin/python3.12
"""moveit_faithful_server_v5_round_down.py — ＝moveit_faithful_server_v5_round.py（cp 複本），只加一項（SPEC_carry_gripper_down.md；使用者 2026-11-24「要加入 夾著東西就是夾爪朝下」）：
  plan_joint 請求帶 "path_down": tol（rad）→ MotionPlanRequest.path_constraints 加一個 OrientationConstraint：
    link wrist_3_link（與 tool0 同方向；tool0 不在規劃群組，2026-11-24 實測會讓 move_group 當掉）、frame world、目標姿態＝繞 x 轉 180°（z 軸朝 world −z）、x／y 容差＝tol、z 容差＝π（繞垂直軸不限）、XYZ 歐拉角參數化（預設）。
    依據（MoveIt jazzy kinematic_constraint.cpp OrientationConstraint::decide）：diff＝R_目標ᵀ·R_link，intrinsic XYZ 歐拉角 (a,b,c)；
    link z 軸＝Rx(a)Ry(b)·ez 與 c 無關 → z 容差 π 只放開繞垂直軸，傾斜＝acos(cos a·cos b) ≤ acos(cos² tol)。
    容差 0.1 rad＝MoveIt 2 教學 move_group_interface_tutorial.cpp 路徑約束範例值（使用者 2026-11-24 同意）。
  沒帶 path_down → 與 v5_round 完全相同。
〔v5_round 原說明〕moveit_faithful_server_v5_round.py — 同 moveit_faithful_server_v4_box.py，加一個指令（使用者 2026-11-14：規劃用圓角方塊＝方塊⊕半徑 r 球）；v4 不改。
新指令：
  {"cmd":"scene_prims", "objects":[{"id", "prims":[{"type":"box"|"cylinder"|"sphere", "center":[3], "quat":[x,y,z,w], "dims":[...]}]}], "remove":[id...]}
     → 每個物體一個 CollisionObject，多個 SolidPrimitive（BOX dims=[x,y,z]；CYLINDER dims=[高, 半徑]，軸＝primitive z；SPHERE dims=[半徑]），ADD（同 id 即替換）。
〔v4 原說明〕moveit_faithful_server_v4_box.py — moveit_faithful_server_v3_pad.py 加兩個指令（使用者 2026-11-14：場景物體改用方塊、放大 3 cm）；v2/v3 不改。
新指令：
  {"cmd":"scene_box", "objects":[{"id","center":[3],"quat":[x,y,z,w],"size":[3]}], "remove":[id...]}
     → 場景物體以 SolidPrimitive BOX（primitive_poses＝center/quat，frame world）ADD（同 id 即替換）；回 {"ok","world":[ids]}
  {"cmd":"get_world_box"} → {"objects":{id: {"center","R"（3×3，物體位姿∘primitive 位姿）,"size"}}}（只回方塊物體）
依據：方塊 padding/放大為每面精確外推（geometric_shapes shapes.cpp:345-352）；ADD 同 id＝替換（planning_scene.cpp processCollisionObjectAdd）。
其餘指令同 v3（padding 指令此版只用於 table_link）。
〔v3 原說明〕moveit_faithful_server_v3_pad.py 與 v2 唯一差別：新指令
  {"cmd":"padding", "links":{link: m, ...}} → 經 ApplyPlanningScene（is_diff，PlanningScene.link_padding）設定逐 link padding，
  再用 GetPlanningScene（LINK_PADDING_AND_SCALING）讀回，回 {"ok", "padding":{link: m（全部 link）}}。
依據（MoveIt jazzy f11204b 原始碼）：planning_scene.cpp:1346-1348 diff 帶 link_padding → CollisionEnv::setPadding(vector)
  只更新列出的 link（collision_env.cpp:243-256）；附著物用所附 link 的 padding（collision_env_fcl.cpp:191）；
  場景物體不套 padding（collision_env_fcl.cpp:202）。
其餘指令、協定、需求同 v2（下方原 v2 說明保留）。

〔v2 原說明〕moveit_faithful_server_v2.py — moveit_faithful_server.py 的正規附著版（使用者 2026-11-08 確認；舊檔不改）。

為什麼有 v2（llm_label/experiments/moveit_fcl_dup_urdf_20261108/RESULT.md §9–§10）：
  舊版夾起物體＝「scene REMOVE 場景物體」＋「每次請求在 robot_state 臨時附上一份」；MoveIt 只看到「物體被刪除」，
  PlanningSceneMonitor 合併草稿時（pushDiffs，planning_scene.cpp 361–380）把被刪除且未附著於場景狀態的物體 ACM 條目全刪 →
  抬起用的「物體↔桌面/支撐物」允許遺失（加入後 <0.25 s 就移除時 12/12 遺失）。
  v2 照 MoveIt Task Constructor 官方 demo（moveit_task_constructor ros2 分支 demo/src/pick_place_task.cpp）：
  物體用 attach/detach 在**場景狀態**中換身分（processAttachedCollisionObjectMsg），附著物的 ACM 條目合併時保留。
與舊版的差別：
  - 新指令 attach / detach（各一個 ApplyPlanningScene diff：robot_state.is_diff=True、joint_state＝q＋finger，加 AttachedCollisionObject）。
    attach 不帶形狀 → MoveIt 取場景同名物體，用同一 diff 設的關節角算相對 link 的位姿（setCurrentState 先設關節再處理附著）。
    detach → 依同一 diff 設的關節角，把附著物以目前全域位姿放回場景。
    （同一 diff 必須帶 q：/joint_state_publisher 持續發布全 0，場景關節角會被覆寫。）
  - check / fk / plan_joint / cartesian 的狀態一律 robot_state.is_diff=True（is_diff=False 會清掉場景附著物，conversions.cpp 389–390），
    只帶 6 手臂關節＋finger_joint；附著物沿用場景那份。請求帶 "attached" 一律報錯（舊介面，不支援）。
  - 讀回指令 get_world / get_attached（驗證用）。
  - acm 規則同舊版：基準 ACM＋「table_link ↔ 目前場景每個物體」＋extra。附著物不在場景，不自動允許碰桌面，要靠 extra。

需求：move_group 已啟動（FCL＋nodup：llm_label/moveit/planning_camfix_nodup_launch.py）、shell 已 source ROS2、python3.12。
協定：stdin 一行一個 JSON 指令，stdout 一行一個 JSON 回覆；啟動完成印 "READY"。
  {"cmd":"scene", "objects":[{"id","vertices","faces"}], "remove":[id...]}  → 同舊版；回 {"ok","world":[ids]}
  {"cmd":"acm", "extra":[[a,b],...]}                                         → 同舊版；回 {"ok"}
  {"cmd":"attach", "id", "q":[6 deg], "finger":rad, "link":"tool0", "touch_links":[...]} → 回 {"ok","world","attached"}
  {"cmd":"detach", "id", "q":[6 deg], "finger":rad, "link":"tool0"}         → 回 {"ok","world","attached"}
  {"cmd":"check", "states":[{"q","finger"}]}                                 → 回 {"results":[{"valid","contacts"}]}
  {"cmd":"fk", "q", "finger", "links"} / {"cmd":"plan_joint", "start", ...} / {"cmd":"cartesian", "start", ...} → 同舊版（state 不含 attached）
  {"cmd":"get_world"}    → {"objects":{id: 頂點（world 座標）}}
  {"cmd":"get_attached"} → {"objects":{id: {"link", "vertices"（link 座標）, "touch_links"}}}
"""
import json
import math
import sys

import rclpy
from geometry_msgs.msg import Point, Pose
from moveit_msgs.msg import (AllowedCollisionEntry, AllowedCollisionMatrix, AttachedCollisionObject, CollisionObject, LinkPadding,
                             Constraints, JointConstraint, MotionPlanRequest, OrientationConstraint, PlanningScene, PlanningSceneComponents,
                             RobotState)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetMotionPlan, GetPlanningScene, GetPositionFK, GetStateValidity
from sensor_msgs.msg import JointState
from shape_msgs.msg import Mesh, MeshTriangle, SolidPrimitive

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
    n = rclpy.create_node("llm_label_faithful_server_v5_round_down")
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
        if st.get("attached"):
            raise ValueError("v2 不支援請求附帶 attached；請用 attach/detach 指令")
        rs = RobotState(); rs.is_diff = True
        rs.joint_state.name = ARM + [FINGER]
        rs.joint_state.position = [math.radians(v) for v in st["q"]] + [float(st.get("finger", 0.0))]
        return rs

    def pose_mat(p):
        q = p.orientation; x, y, z, w = q.x, q.y, q.z, q.w
        T = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), p.position.x],
             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), p.position.y],
             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), p.position.z]]
        return T

    def apply_t(T, v):
        return [T[i][0] * v[0] + T[i][1] * v[1] + T[i][2] * v[2] + T[i][3] for i in range(3)]

    def compose(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) + (A[i][3] if j == 3 else 0.0) for j in range(4)] for i in range(3)]

    def obj_vertices(co):
        T0 = pose_mat(co.pose); out = []
        for m, mp in zip(co.meshes, co.mesh_poses):
            T = compose(T0, pose_mat(mp))
            out += [apply_t(T, (p.x, p.y, p.z)) for p in m.vertices]
        return out

    def get_scene(comp):
        r = GetPlanningScene.Request(); r.components.components = comp
        return call(cl["get"], r).scene

    def attached_ids():
        return sorted(a.object.id for a in get_scene(PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS).robot_state.attached_collision_objects)

    def attach_msg(d, op):
        sc = PlanningScene(); sc.is_diff = True
        rs = robot_state(d); sc.robot_state = rs
        a = AttachedCollisionObject(); a.link_name = d.get("link", "tool0")
        a.object.id = d["id"]; a.object.operation = op
        if op == CollisionObject.ADD:
            a.touch_links = list(d["touch_links"])
        rs.attached_collision_objects.append(a)
        return sc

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
            elif cmd in ("attach", "detach"):
                sc = attach_msg(d, CollisionObject.ADD if cmd == "attach" else CollisionObject.REMOVE)
                ok = bool(call(cl["apply"], ApplyPlanningScene.Request(scene=sc)).success)
                res = dict(ok=ok, world=sorted(world_ids()), attached=attached_ids())
            elif cmd == "padding":
                sc = PlanningScene(); sc.is_diff = True
                sc.link_padding = [LinkPadding(link_name=k, padding=float(v)) for k, v in d["links"].items()]
                ok = bool(call(cl["apply"], ApplyPlanningScene.Request(scene=sc)).success)
                s_ = get_scene(PlanningSceneComponents.LINK_PADDING_AND_SCALING)
                res = dict(ok=ok, padding={p.link_name: p.padding for p in s_.link_padding})
            elif cmd == "scene_box":
                cur = set(world_ids())
                sc = PlanningScene(); sc.is_diff = True
                for rid in d.get("remove", []):
                    if rid in cur:
                        co = CollisionObject(); co.id = rid; co.header.frame_id = "world"; co.operation = CollisionObject.REMOVE
                        sc.world.collision_objects.append(co)
                for o in d.get("objects", []):
                    co = CollisionObject(); co.id = o["id"]; co.header.frame_id = "world"; co.operation = CollisionObject.ADD
                    p0 = Pose(); p0.orientation.w = 1.0; co.pose = p0
                    sp = SolidPrimitive(); sp.type = SolidPrimitive.BOX; sp.dimensions = [float(v) for v in o["size"]]
                    p = Pose(); p.position.x, p.position.y, p.position.z = [float(v) for v in o["center"]]
                    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = [float(v) for v in o["quat"]]
                    co.primitives = [sp]; co.primitive_poses = [p]
                    sc.world.collision_objects.append(co)
                ok = bool(call(cl["apply"], ApplyPlanningScene.Request(scene=sc)).success)
                res = dict(ok=ok, world=sorted(world_ids()))
            elif cmd == "scene_prims":
                cur = set(world_ids())
                sc = PlanningScene(); sc.is_diff = True
                for rid in d.get("remove", []):
                    if rid in cur:
                        co = CollisionObject(); co.id = rid; co.header.frame_id = "world"; co.operation = CollisionObject.REMOVE
                        sc.world.collision_objects.append(co)
                TY = {"box": SolidPrimitive.BOX, "cylinder": SolidPrimitive.CYLINDER, "sphere": SolidPrimitive.SPHERE}
                for o in d.get("objects", []):
                    co = CollisionObject(); co.id = o["id"]; co.header.frame_id = "world"; co.operation = CollisionObject.ADD
                    p0 = Pose(); p0.orientation.w = 1.0; co.pose = p0
                    for pr in o["prims"]:
                        sp = SolidPrimitive(); sp.type = TY[pr["type"]]; sp.dimensions = [float(v) for v in pr["dims"]]
                        p = Pose(); p.position.x, p.position.y, p.position.z = [float(v) for v in pr["center"]]
                        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = [float(v) for v in pr.get("quat", [0, 0, 0, 1])]
                        co.primitives.append(sp); co.primitive_poses.append(p)
                    sc.world.collision_objects.append(co)
                ok = bool(call(cl["apply"], ApplyPlanningScene.Request(scene=sc)).success)
                res = dict(ok=ok, world=sorted(world_ids()))
            elif cmd == "get_world_box":
                s_ = get_scene(PlanningSceneComponents.WORLD_OBJECT_GEOMETRY); out = {}
                for co in s_.world.collision_objects:
                    if len(co.primitives) == 1 and co.primitives[0].type == SolidPrimitive.BOX:
                        T = compose(pose_mat(co.pose), pose_mat(co.primitive_poses[0]))   # 物體位姿 ∘ primitive 位姿
                        out[co.id] = dict(center=[T[0][3], T[1][3], T[2][3]], R=[row[:3] for row in T],
                                          size=list(co.primitives[0].dimensions))
                res = dict(objects=out)
            elif cmd == "get_world":
                s_ = get_scene(PlanningSceneComponents.WORLD_OBJECT_GEOMETRY)
                res = dict(objects={co.id: obj_vertices(co) for co in s_.world.collision_objects})
            elif cmd == "get_attached":
                s_ = get_scene(PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
                res = dict(objects={a.object.id: dict(link=a.link_name, vertices=obj_vertices(a.object), touch_links=list(a.touch_links))
                                    for a in s_.robot_state.attached_collision_objects})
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
                if d.get("path_down") is not None:
                    tol = float(d["path_down"])
                    if not (0.0 < tol < math.pi / 2):
                        raise ValueError(f"path_down 容差不合理：{tol}")
                    oc = OrientationConstraint(); oc.header.frame_id = "world"; oc.link_name = "wrist_3_link"   # tool0 不在 ur5e_arm 群組內（move_group 報 Link not found 後 segfault）；wrist_3_link→tool0 旋轉＝單位矩陣（URDF wrist_3-flange∘flange-tool0）
                    oc.orientation.x, oc.orientation.y, oc.orientation.z, oc.orientation.w = 1.0, 0.0, 0.0, 0.0
                    oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = tol; oc.absolute_z_axis_tolerance = math.pi
                    oc.parameterization = OrientationConstraint.XYZ_EULER_ANGLES; oc.weight = 1.0
                    pc = Constraints(); pc.orientation_constraints.append(oc); mpr.path_constraints = pc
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
