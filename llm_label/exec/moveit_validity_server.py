#!/usr/bin/python3.12
"""moveit_validity_server.py — 常駐子行程：stdin 收 JSON 指令、用 MoveIt 服務做場景設定與狀態碰撞檢查，stdout 回 JSON

需已啟動 `ros2 launch ur5e_2f140_planning planning_bridge_launch.py`（move_group 提供 /apply_planning_scene、/check_state_validity）
且在已 source ROS2 的 shell 由 python3.12 執行。
指令（一行一個 JSON）：
  {"cmd": "scene", "objects": [{"id", "size":[3], "position":[3]}...], "remove": ["id", ...]}
      → 以 base frame（同 planning_bridge 的 "world"）軸對齊方塊 ADD；remove 列出的 id 中「本服務已加入過且仍存在」者以 REMOVE 移除
        （REMOVE 不存在的 id 會讓 ApplyPlanningScene 失敗，2026-10-12 實測）。啟動時不知道 move_group 既有物體 → 第一次 scene
        指令的 remove 一律嘗試；失敗時改為逐一移除並略過不存在者（回報 skipped）。回 {"ok": true, "skipped": [...]}
  {"cmd": "check", "joints_deg": [[6], ...]}
      → 每組關節角：GetStateValidity(group = "ur5e_arm"，SRDF 定義；夾爪關節取 move_group 目前狀態預設值）
        回 {"results": [{"valid": bool, "contacts": [[body1, body2, depth], ...]}, ...]}
啟動完成印 "READY"。
選項（環境變數，2026-10-21 加）：LLM_ALLOW_TABLE_OBJECTS=1 → 每次 scene 指令後，讀出 move_group 目前完整 ACM，
  設定「table_link ↔ 本服務加入且仍存在的每個物體」為允許接觸、移除已刪物體的條目，再整份送回。
  （實測：is_diff 只送部分條目會取代整個 ACM，故必須讀出整份再改；整份送回時 SRDF 的 3 組「零件對自己」項會消失，其餘 45 組零件對保留。）
  未設定＝原行為（不動 ACM）。
"""
import json
import math
import os
import sys

import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import (AllowedCollisionEntry, AllowedCollisionMatrix, CollisionObject, PlanningScene,
                             PlanningSceneComponents, RobotState)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene, GetStateValidity
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
GROUP = "ur5e_arm"
TABLE = "table_link"
ALLOW_TABLE_OBJECTS = os.environ.get("LLM_ALLOW_TABLE_OBJECTS") == "1"


def call(node, client, req):
    f = client.call_async(req)
    rclpy.spin_until_future_complete(node, f, timeout_sec=20.0)
    if f.result() is None:
        raise RuntimeError("service call timeout")
    return f.result()


def main():
    rclpy.init()
    node = rclpy.create_node("llm_label_validity_server")
    cs = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
    cv = node.create_client(GetStateValidity, "/check_state_validity")
    cg = node.create_client(GetPlanningScene, "/get_planning_scene")
    for c in (cs, cv, cg):
        if not c.wait_for_service(timeout_sec=30.0):
            print(json.dumps({"error": "service not available"}), flush=True)
            return
    present = None                                    # None = 未知（啟動後尚未同步）

    def apply(adds, removes):
        sc = PlanningScene(); sc.is_diff = True
        for rid in removes:
            co = CollisionObject(); co.header.frame_id = "world"; co.id = rid; co.operation = CollisionObject.REMOVE
            sc.world.collision_objects.append(co)
        for o in adds:
            co = CollisionObject(); co.header.frame_id = "world"; co.id = o["id"]; co.operation = CollisionObject.ADD
            p = SolidPrimitive(); p.type = SolidPrimitive.BOX; p.dimensions = [float(v) for v in o["size"]]
            ps = Pose(); ps.position.x, ps.position.y, ps.position.z = [float(v) for v in o["position"]]
            ps.orientation.w = 1.0
            co.primitives = [p]; co.primitive_poses = [ps]
            sc.world.collision_objects.append(co)
        return bool(call(node, cs, ApplyPlanningScene.Request(scene=sc)).success)

    def sync_acm(present_ids, removed_ids):
        """讀出完整 ACM → 移除 removed_ids 條目 → table_link ↔ present_ids 設為允許 → 整份送回。"""
        r = GetPlanningScene.Request(); r.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        a = call(node, cg, r).scene.allowed_collision_matrix
        names = list(a.entry_names)
        allow = {(names[i], names[j]) for i in range(len(names)) for j in range(len(names)) if a.entry_values[i].enabled[j]}
        names = [x for x in names if x not in removed_ids]
        for x in [TABLE] + sorted(present_ids):
            if x not in names:
                names.append(x)
        for o in present_ids:
            allow |= {(TABLE, o), (o, TABLE)}
        m = AllowedCollisionMatrix(); m.entry_names = names
        m.entry_values = [AllowedCollisionEntry(enabled=[(x, y) in allow for y in names]) for x in names]
        m.default_entry_names = list(a.default_entry_names); m.default_entry_values = list(a.default_entry_values)
        sc = PlanningScene(); sc.is_diff = True; sc.allowed_collision_matrix = m
        return bool(call(node, cs, ApplyPlanningScene.Request(scene=sc)).success)

    print("READY", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        if d["cmd"] == "scene":
            rem, skipped = list(d.get("remove", [])), []
            if present is not None:
                skipped = [r_ for r_ in rem if r_ not in present]
                rem = [r_ for r_ in rem if r_ in present]
                ok = apply([], rem)
            else:
                ok = apply([], rem)
                if not ok:                                  # 不知道哪些存在 → 逐一試
                    ok = True
                    for r_ in rem:
                        if not apply([], [r_]):
                            skipped.append(r_)
            present = (present or set()) - set(d.get("remove", []))
            ok = ok and apply(d.get("objects", []), [])
            present |= {o["id"] for o in d.get("objects", [])}
            if ALLOW_TABLE_OBJECTS:
                ok = ok and sync_acm(present, set(d.get("remove", [])) - present)
            print(json.dumps({"ok": ok, "skipped": skipped}), flush=True)
        elif d["cmd"] == "check":
            out = []
            for q in d["joints_deg"]:
                req = GetStateValidity.Request(); rs = RobotState(); js = JointState()
                js.name = J; js.position = [math.radians(v) for v in q]; rs.joint_state = js
                req.robot_state = rs; req.group_name = GROUP
                r = call(node, cv, req)
                out.append({"valid": bool(r.valid),
                            "contacts": [[c.contact_body_1, c.contact_body_2, round(float(c.depth), 4)] for c in r.contacts]})
            print(json.dumps({"results": out}), flush=True)
        else:
            print(json.dumps({"error": f"unknown cmd {d['cmd']}"}), flush=True)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
