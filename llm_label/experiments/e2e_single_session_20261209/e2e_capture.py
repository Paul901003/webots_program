#!/usr/bin/python3
"""e2e_capture.py — SPEC.md（e2e_single_session_20261209，使用者 2026-12-09「好」）。★ 新檔。

管線端（換實機時不改）只用 ROS2 介面：
  手臂＝/ur5e/arm_controller/follow_joint_trajectory、關節＝/ur5e/joint_states、影像＝E2E_IMAGE_TOPIC（預設 /camera/color/image_color）。
  相機位姿＝FK(實測關節角) × 外參（UR5e toolSlot 0,0.1,0 → 相機 0,-0.03,0.1, Rz 90°；同 world UR5E_CAMERA 與 ycb_multicam_capture 的 mount）。
  拍照路徑＝A-4 預先規劃的 planned_paths_multi_n12_x+035.json（以工作空間球為障礙，不需知道物體；終點與 A-3 selected_n12 關節差 ≤0.057°，2026-12-09 實測）。
評估端（只在 Webots，管線不得使用）：Sup（llm_label_e2e_sup）擺場景、讀相機真值位姿（檢查 b）。

輸出：<out>/captures/multi_<組>/<scene>/view_*.png＋view_*_pose.json（同 captures_fast 格式）、<out>/capture_meta.json（含檢查 b 每視角差值）。
"""
import argparse
import os
import datetime
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Duration

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label" / "experiments" / "sayplan_nl_20261111"))
from grasp_phys_ros2 import Sup  # noqa: E402  (評估層：物體擺放、真值)

J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
G = ["ROBOTIQ 2F-140 Gripper::left finger joint", "ROBOTIQ 2F-140 Gripper::right finger joint"]
HOME = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
ROBOT_BASE = [-0.4, 0.0, 0.0]
TARGET = [0.35, 0.0, 0.0]
SENSOR_OFFSET = [0.005, 0.0, 0.0]
PATHS = REPO / "data" / "viewpoints" / "planned_paths_multi_n12_x+035.json"
IMAGE_TOPIC = os.environ.get("E2E_IMAGE_TOPIC", "/camera/color/image_color")   # Webots 預設；實機改 realsense2_camera 的 color topic
SETTLE_S = 1.0
# D455 proto（protos/IntelRealsenseD455.proto）內 Camera { translation 0.005 0 0 }：影像由感測器渲染。
# 2026-12-09 實測：captures_fast 的 pose 與「FK×機身 mount」固定差 (5.0, 0, 0) mm（相機座標系，x＝視線方向），新舊影像平移 <1 px
# → 舊資料記的是感測器中心，故 FK 補此項以與 captures_fast／hull 一致。          # 到點後等待（模擬秒）再取影像
COLLISION_SEL = REPO / "llm_label" / "experiments" / "sayplan_nl_20261111" / "collision_select.json"


# ── FK（照 controllers/ycb_multicam_capture/ycb_multicam_capture.py fk，加 toolSlot→相機外參）──
def _tf(xyz=(0, 0, 0), axis=None, angle=0.0):
    T = np.eye(4); T[:3, 3] = xyz
    if axis is not None:
        a = np.asarray(axis, float); a /= np.linalg.norm(a); x, y, z = a; c, s, C = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
        T[:3, :3] = [[c + x*x*C, x*y*C - z*s, x*z*C + y*s], [y*x*C + z*s, c + y*y*C, y*z*C - x*s], [z*x*C - y*s, z*y*C + x*s, c + z*z*C]]
    return T


def cam_pose_fk(q_rad):
    j = q_rad
    T = _tf(ROBOT_BASE) @ _tf([0, 0, 0.163]) @ _tf(axis=[0, 0, 1], angle=j[0])
    T = T @ _tf([0, 0.138, 0]) @ _tf(axis=[0, 1, 0], angle=j[1]) @ _tf(axis=[0, 1, 0], angle=math.pi / 2)
    T = T @ _tf([0, -0.131, 0.425]) @ _tf(axis=[0, 1, 0], angle=j[2])
    T = T @ _tf([0, 0, 0.392]) @ _tf(axis=[0, 1, 0], angle=j[3]) @ _tf(axis=[0, 1, 0], angle=math.pi / 2)
    T = T @ _tf([0, 0.127, 0]) @ _tf(axis=[0, 0, 1], angle=j[4])
    T = T @ _tf([0, 0, 0.1]) @ _tf(axis=[0, 1, 0], angle=j[5])          # wrist_3
    T = T @ _tf([0, 0.1, 0])                                             # toolSlot
    T = T @ _tf([0, -0.03, 0.1], axis=[0, 0, 1], angle=1.5708)           # UR5E_CAMERA mount（D455 機身節點）
    T = T @ _tf(SENSOR_OFFSET)                                           # 機身→感測器（影像渲染中心）；外參＝mount∘此項，實機換手眼校正
    return T


def rpy(R):   # 同 ycb_supervisor_four_view_multi_fast.rot_mat_to_rpy
    sy = math.hypot(R[0][0], R[1][0])
    if sy > 1e-9:
        return math.atan2(R[2][1], R[2][2]), math.atan2(-R[2][0], sy), math.atan2(R[1][0], R[0][0])
    return math.atan2(-R[1][2], R[1][1]), math.atan2(-R[2][0], sy), 0.0


def el_az_name(origin, target):   # 同 controllers/ycb_supervisor_multicam/gen_multicam_world.el_az_name
    d = np.asarray(origin, float) - np.asarray(target, float); dist = float(np.linalg.norm(d))
    el = round(math.degrees(math.asin(max(-1.0, min(1.0, d[2] / max(dist, 1e-9))))))
    if el >= 88:
        return "view_el90"
    return f"view_el{el:02d}_az{round(math.degrees(math.atan2(d[1], d[0])) % 360):03d}"


def dur(t):
    return Duration(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


class Hw(Node):
    """管線端硬體介面（Webots 與實機相同 topic/action）。"""
    def __init__(self):
        super().__init__("e2e_capture"); self.js = None; self.img = None
        self.create_subscription(JointState, "/ur5e/joint_states", lambda m: setattr(self, "js", m), 10)
        self.create_subscription(Image, IMAGE_TOPIC, lambda m: setattr(self, "img", m), 2)
        self.arm = ActionClient(self, FollowJointTrajectory, "/ur5e/arm_controller/follow_joint_trajectory")
        self.grip = ActionClient(self, FollowJointTrajectory, "/ur5e/gripper_controller/follow_joint_trajectory")

    def run(self, ac, names, pts, times):
        g = FollowJointTrajectory.Goal(); g.trajectory.joint_names = names
        for q, t in zip(pts, times):
            p = JointTrajectoryPoint(); p.positions = [float(v) for v in q]; p.time_from_start = dur(t); g.trajectory.points.append(p)
        f = ac.send_goal_async(g); rclpy.spin_until_future_complete(self, f, timeout_sec=30)
        h = f.result()
        if h is None or not h.accepted:
            raise RuntimeError("軌跡未被接受")
        r = h.get_result_async(); rclpy.spin_until_future_complete(self, r, timeout_sec=300)
        if r.result() is None:
            raise RuntimeError("軌跡逾時")
        return r.result().result.error_code

    def spin_for(self, sec):
        t0 = time.time()
        while time.time() - t0 < sec:
            rclpy.spin_once(self, timeout_sec=0.05)

    def q(self):
        d = dict(zip(self.js.name, self.js.position)); return [d[j] for j in J]

    def fresh_image(self, timeout=10.0):
        self.img = None; t0 = time.time()
        while self.img is None:
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.time() - t0 > timeout:
                raise RuntimeError(f"收不到 {IMAGE_TOPIC}")
        m = self.img
        if m.encoding not in ("bgra8", "bgr8"):
            raise RuntimeError(f"未預期的影像編碼 {m.encoding}")
        ch = 4 if m.encoding == "bgra8" else 3
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, ch)
        return a[:, :, :3].copy(), m


def spawn_scene(sup, scene):
    g = scene.split("_")[0].rstrip("0123456789"); n = scene.split("_")[0][len(g):]
    ann = json.loads((REPO / "data" / "labels" / g / n / scene / "actual" / "annotations.json").read_text())["images"][0]["objects"]
    sel = json.loads(COLLISION_SEL.read_text())["collision"]
    objs = []
    for o in ann:   # 同 phys_llm_v5c2_sync.py L161-167（碰撞模型同正式物理）
        x = dict(name=o["name"], position_m=o["position_m"], rotation_axis_angle=o["rotation_axis_angle"]); c = sel.get(o["name"])
        if c is not None and c["kind"] == "obb":
            x["obb"] = {k: c[k] for k in ("size", "translation", "theta")}
        elif c is not None:
            x["mbox"] = c["boxes"]
        objs.append(x)
    sup.cmd(cmd="spawn_scene", objects=objs)
    return g


def capture(nd, sup, scene, out, check_truth=True):
    """管線拍照段。sup 只用於 check_truth（評估）。回傳 meta。"""
    P = json.loads(PATHS.read_text())
    g = scene.split("_")[0].rstrip("0123456789"); n = scene.split("_")[0][len(g):]
    sdir = out / "captures" / f"multi_{g}{n}" / scene; sdir.mkdir(parents=True, exist_ok=False)
    views = []
    for k, seg in enumerate(P["paths"]):
        wp = seg["waypoints"]
        pts = [w["positions"] for w in wp]; ts = [max(w["time_from_start"], 0.02 * (i + 1)) for i, w in enumerate(wp)]
        err = nd.run(nd.arm, J, pts, ts)
        if err != 0:
            raise RuntimeError(f"路徑 {seg['from_id']}→{seg['to_id']} error_code={err}")
        if seg["to_id"] == "home":
            continue
        t_set = time.time()
        sup.cmd(cmd="wait", sec=SETTLE_S) if sup is not None else time.sleep(SETTLE_S)
        nd.spin_for(0.5)
        q = nd.q(); img, msg = nd.fresh_image()
        T = cam_pose_fk(q); pos = T[:3, 3].tolist(); r = rpy(T[:3, :3])
        name = el_az_name(pos, TARGET)
        if (sdir / f"{name}.png").exists():
            raise RuntimeError(f"視角名重複 {name}")
        if not cv2.imwrite(str(sdir / f"{name}.png"), img):
            raise RuntimeError("存圖失敗")
        jd = [math.degrees(v) for v in q]
        (sdir / f"{name}_pose.json").write_text(json.dumps(dict(
            capture_name=name,
            camera=dict(position_m=dict(x=pos[0], y=pos[1], z=pos[2]), rotation_rpy_rad=dict(roll=r[0], pitch=r[1], yaw=r[2]),
                        rotation_rpy_deg=dict(roll=math.degrees(r[0]), pitch=math.degrees(r[1]), yaw=math.degrees(r[2]))),
            joint_deg=jd, files=dict(rgb=f"{name}.png", depth_visualization=None, depth_raw_npy=None),
            source="e2e_capture.py：位姿＝FK(實測關節)×外參；影像＝" + IMAGE_TOPIC), indent=1))
        v = dict(view=name, to_id=seg["to_id"], joint_deg=jd, plan_end_deg=[math.degrees(a) for a in wp[-1]["positions"]],
                 cam_fk=dict(pos=pos, rpy=list(r)), img_stamp=[msg.header.stamp.sec, msg.header.stamp.nanosec], encoding=msg.encoding,
                 wall_settle_s=round(time.time() - t_set, 3))
        if check_truth:
            c = sup.cmd(cmd="camera_pose"); R = np.array(c["rot"]).reshape(3, 3)
            c["pos"] = (np.array(c["pos"]) + R @ np.array(SENSOR_OFFSET)).tolist()   # 機身節點真值 → 感測器中心
            dang = math.degrees(math.acos(max(-1, min(1, (np.trace(T[:3, :3].T @ R) - 1) / 2))))
            v["cam_truth"] = dict(pos=c["pos"], rpy=list(rpy(R)), t=c["t"])
            v["check_b"] = dict(dpos_mm=round(1000 * float(np.linalg.norm(np.array(pos) - np.array(c["pos"]))), 4), dang_deg=round(dang, 5))
        views.append(v)
        print(f"[capture] {k:2d} {name} check_b={v.get('check_b')}", flush=True)
    meta = dict(script="llm_label/experiments/e2e_single_session_20261209/e2e_capture.py", spec="SPEC.md", scene=scene,
                built=datetime.datetime.now().isoformat(timespec="seconds"), paths=str(PATHS.relative_to(REPO)), settle_s=SETTLE_S, views=views)
    (out / "capture_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return meta


def go_home(nd):
    nd.run(nd.grip, G, [[0.0, 0.0]], [1.0]); nd.run(nd.arm, J, [[math.radians(v) for v in HOME]], [5.0])
    nd.spin_for(1.0)
    if max(abs(math.degrees(a) - b) for a, b in zip(nd.q(), HOME)) > 0.5:
        raise RuntimeError(f"手臂未到 HOME：{[math.degrees(a) for a in nd.q()]}")


def main():
    """單獨測試拍照段（launch 由呼叫端負責）：home → 擺場景＋落定 → 拍 12 視角。"""
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    if (out / "captures").exists():
        raise FileExistsError(out / "captures")
    out.mkdir(parents=True, exist_ok=True)
    rclpy.init(); nd = Hw(); sup = Sup()
    for ac in (nd.arm, nd.grip):
        if not ac.wait_for_server(timeout_sec=60):
            raise RuntimeError("找不到 follow_joint_trajectory action")
    t0 = time.time()
    while nd.js is None:
        rclpy.spin_once(nd, timeout_sec=0.1)
        if time.time() - t0 > 30:
            raise RuntimeError("收不到 joint_states")
    go_home(nd)
    spawn_scene(sup, a.scene); sup.cmd(cmd="wait", sec=1.5)
    T0 = time.time(); capture(nd, sup, a.scene, out); print(f"[capture] 完成，牆鐘 {time.time() - T0:.1f}s", flush=True)
    nd.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
