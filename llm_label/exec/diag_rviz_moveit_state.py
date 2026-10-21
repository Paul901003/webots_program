#!/usr/bin/python3.12
"""diag_rviz_moveit_state.py — 診斷：在 RViz 用 MoveIt 自己的機器人模型（move_group 的 robot_description/SRDF）顯示姿態的碰撞外殼，
並標出 MoveIt /check_state_validity 回報的接觸點。只印不存資料（只寫 RViz 參數檔）。

用途（2026-10-21）：確認 MoveIt 回報的「手指 ↔ 前臂」接觸是否為誤判——看 MoveIt 把前臂/手指碰撞外殼放在哪裡、接觸點在哪裡。
做法：
  1. 從 /move_group 讀 robot_description、robot_description_semantic，寫成 rviz2 參數檔（--params-out）。
  2. 對姿態檔每個姿態呼叫 /check_state_validity（group ur5e_arm，只給 6 個手臂關節，同 moveit_validity_server）取接觸對與位置。
  3. 依序循環發布 moveit_msgs/DisplayRobotState 到 /llm_label_diag/display_robot_state（夾爪關節全 0，同 planning_bridge），
     接觸到的 robot link 以紅色高亮；接觸點以紅球、姿態名與接觸對以文字發布到 /llm_label_diag/contacts（MarkerArray）。
需求：planning_bridge_launch 已啟動、shell 已 source ROS2；planning scene 內不應有殘留物體（會印出 world objects 供確認）。
用法：diag_rviz_moveit_state.py <pose_file.json> [--hold 20] [--only 名稱] [--params-out 路徑]
  另一終端機：rviz2 -d llm_label/exec/diag_rviz_moveit_state.rviz --ros-args --params-file <params-out>
"""
import argparse
import json
import math
import time

import rclpy
import yaml
from geometry_msgs.msg import Point
from moveit_msgs.msg import DisplayRobotState, ObjectColor, RobotState
from moveit_msgs.srv import GetPlanningScene, GetStateValidity
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
GRIP = ["finger_joint", "left_inner_knuckle_joint", "left_inner_finger_joint",
        "right_outer_knuckle_joint", "right_inner_knuckle_joint", "right_inner_finger_joint"]
TOPIC_STATE, TOPIC_MARK = "/llm_label_diag/display_robot_state", "/llm_label_diag/contacts"


def call(n, c, req):
    f = c.call_async(req); rclpy.spin_until_future_complete(n, f, timeout_sec=10)
    if f.result() is None:
        raise RuntimeError(f"服務呼叫逾時：{c.srv_name}")
    return f.result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pose_file")
    ap.add_argument("--hold", type=float, default=20.0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--params-out", default="/tmp/llm_label_rviz_moveit_params.yaml")
    a = ap.parse_args()
    poses = json.load(open(a.pose_file))["poses"]
    if a.only:
        poses = [p for p in poses if p["name"] == a.only]
        if not poses:
            raise ValueError(f"姿態檔中沒有 {a.only}")

    rclpy.init(); n = rclpy.create_node("diag_rviz_moveit_state")
    gp = n.create_client(GetParameters, "/move_group/get_parameters")
    sv = n.create_client(GetStateValidity, "/check_state_validity")
    gs = n.create_client(GetPlanningScene, "/get_planning_scene")
    for c in (gp, sv, gs):
        if not c.wait_for_service(timeout_sec=10):
            raise RuntimeError(f"找不到服務 {c.srv_name}（planning_bridge_launch 有啟動嗎？）")

    r = GetParameters.Request(); r.names = ["robot_description", "robot_description_semantic"]
    vals = [v.string_value for v in call(n, gp, r).values]
    if not all(vals):
        raise RuntimeError("move_group 參數 robot_description / robot_description_semantic 讀不到")
    with open(a.params_out, "w") as f:
        yaml.safe_dump({"/**": {"ros__parameters": dict(zip(r.names, vals))}}, f, allow_unicode=True)
    print(f"RViz 參數檔：{a.params_out}", flush=True)

    r = GetPlanningScene.Request(); r.components.components = 1023
    print("planning scene world objects:", [o.id for o in call(n, gs, r).scene.world.collision_objects], flush=True)

    items = []
    for p in poses:
        req = GetStateValidity.Request(); rs = RobotState(); js = JointState()
        js.name = J; js.position = [math.radians(v) for v in p["joint_deg"]]; rs.joint_state = js
        req.robot_state = rs; req.group_name = "ur5e_arm"
        res = call(n, sv, req)
        cts = [(x.contact_body_1, x.body_type_1, x.contact_body_2, x.body_type_2, x.depth,
                (x.position.x, x.position.y, x.position.z)) for x in res.contacts]
        items.append((p, res.valid, cts))
        print(f"{p['name']} valid={res.valid}", flush=True)
        for b1, t1, b2, t2, d, pos in cts:
            print("   %-24s %-24s depth=%.4f pos=(%.3f,%.3f,%.3f)" % (b1, b2, d, *pos), flush=True)

    ps = n.create_publisher(DisplayRobotState, TOPIC_STATE, 1)
    pm = n.create_publisher(MarkerArray, TOPIC_MARK, 1)
    red = ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)
    try:
        while rclpy.ok():
            for k, (p, valid, cts) in enumerate(items):
                print(f"[{k}] 顯示 {p['name']}（MoveIt valid={valid}）", flush=True)
                msg = DisplayRobotState()
                msg.state.joint_state.name = J + GRIP
                msg.state.joint_state.position = [math.radians(v) for v in p["joint_deg"]] + [0.0] * len(GRIP)
                links = sorted({b for b1, t1, b2, t2, *_ in cts for b, t in ((b1, t1), (b2, t2)) if t == 0})
                msg.highlight_links = [ObjectColor(id=l, color=red) for l in links]
                ma = MarkerArray(); clr = Marker(); clr.action = Marker.DELETEALL; ma.markers.append(clr)
                for i, (b1, t1, b2, t2, d, pos) in enumerate(cts):
                    m = Marker(); m.header.frame_id = "world"; m.ns = "contact"; m.id = i; m.type = Marker.SPHERE
                    m.pose.position = Point(x=pos[0], y=pos[1], z=pos[2]); m.pose.orientation.w = 1.0
                    m.scale.x = m.scale.y = m.scale.z = 0.015; m.color = red; ma.markers.append(m)
                t = Marker(); t.header.frame_id = "world"; t.ns = "label"; t.id = 0; t.type = Marker.TEXT_VIEW_FACING
                t.pose.position = Point(x=0.0, y=0.0, z=1.0); t.pose.orientation.w = 1.0; t.scale.z = 0.04
                t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
                t.text = f"[{k}] {p['name']}  valid={valid}\n" + "\n".join(
                    f"{b1} - {b2}  {d * 1000:.1f}mm" for b1, t1, b2, t2, d, pos in cts)
                ma.markers.append(t)
                end = time.time() + a.hold
                while time.time() < end and rclpy.ok():
                    ps.publish(msg); pm.publish(ma)
                    rclpy.spin_once(n, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
