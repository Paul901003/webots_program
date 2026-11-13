#!/usr/bin/python3
"""grasp_phys_ros2.py — Webots 物理夾取測試，手臂與夾爪全部經 ROS2 控制（使用者 2026-11-11「a」「是」）。
前置：llm_label/ros2/grasp_webots_launch.py 在跑（ROS_DOMAIN_ID 相同、PYENV_VERSION=system；arm_controller / gripper_controller 為
  JointTrajectoryController，驗證 1、2 已通過：ros2_arm_check.py、ros2_gripper_check.py）。
輸入：grasp_traj_export.json（MoveIt 規劃的夾取軌跡：rrt→cartesian 下探→gripper→cartesian 抬起；角度為度、times 為秒）。
每筆（物體 × yaw）：
  1. 物體 Supervisor（LABSUP，TCP 5578）在 WS_CENTER (0.35, 0, 0) 以 yaw 生成，等 SETTLE 秒，讀位置 p0。
  2. 經 /ur5e/arm_controller/follow_joint_trajectory 依序送 rrt、下探段（時間 × TIME_SCALE）。
  3. 可用力矩設 TORQUE（/ur5e/gripper_torque_limit），經 /ur5e/gripper_controller 合爪到 CLOSE_POS 0.7 rad（同 llm_label_traj_viewer / live_exec：下令全合、碰到物體時停在表面，
     與規劃的接觸角 close_finger 不同；記錄兩者），再以 detect_grip 判定夾住（真實 Robotiq gOBJ 對應）；非 "object" 不抬起、記失敗。
  4. 送抬起段，等 HOLD 秒，讀位置 p1。成功＝p1.z − p0.z ≥ LIFT_OK（0.05 m）。
  5. 開爪、手臂回 HOME（單點 5 s）、移除物體。
TIME_SCALE（預設 3）：MoveIt 給的時間（rrt 約 2 s、下探約 0.5 s）在物理模擬中偏快，放慢 3 倍執行；路徑點不變。這是我們的選擇。
接觸點（2026-11-12 加）：detect_grip 後讀 Supervisor contacts（UR5e＋夾爪全部 Solid、物體）與物體位姿，存 contacts_closed。
力度紀錄（2026-11-11 加）：合爪起到抬起後 HOLD 結束，全部 /ur5e/gripper_effort 訊息存 effort_trace，各階段起點索引存 effort_phase_index。
碰撞體（2026-11-12 加，使用者「好」）：--obb collision_obb.json → 該檔有的物體以貼合旋轉 Box 當碰撞體（只跑這些物體），記錄 collision="obb"；
  不給＝原 _make_vrml 碰撞體（collision="orig"）。
  --collision collision_select.json（2026-11-12 加，使用者選 1）→ 每物體 kind＝obb（單一旋轉 Box）或 mbox（多 Box 組合），只跑檔內物體；記錄 collision＝kind。
輸出：同資料夾 grasp_phys_ros2.json；stdout 每筆結果。--limit N 只跑前 N 筆；--names 只跑指定物體。
"""
import argparse
import json
import math
import socket
import sys
import time
from pathlib import Path

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray
from builtin_interfaces.msg import Duration

HERE = Path(__file__).resolve().parent
J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
G = ["ROBOTIQ 2F-140 Gripper::left finger joint", "ROBOTIQ 2F-140 Gripper::right finger joint"]
HOME = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
POS = (0.35, 0.0, 0.0)
CLOSE_POS, SETTLE, HOLD, LIFT_OK = 0.7, 1.5, 2.0, 0.05   # SETTLE 1.5 s 同資料集 SCENE_SETTLE_SEC（2026-11-11）
# 夾住判定（2026-11-11）：取代固定等 GRIP_HOLD 1 s。STILL_S/STILL_EPS/TORQ_FRAC/END_EPS/DETECT_TIMEOUT 為我們的選擇；
# TORQUE＝兩指可用力矩 N·m，0.85 同 protos/llm_label/Robotiq2f140GripperLL.proto（2026-10-21 使用者選定；≈10 N 為估算、未實測）
STILL_S, STILL_EPS, TORQ_FRAC, END_EPS, DETECT_TIMEOUT, TORQUE = 0.2, 0.002, 0.95, 0.01, 3.0, 0.85


def dur(t):
    return Duration(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


class Sup:
    def __init__(self, port=5578):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=60); self.f = self.s.makefile("r")

    def cmd(self, **d):
        self.s.sendall((json.dumps(d) + "\n").encode()); r = json.loads(self.f.readline())
        if "error" in r:
            raise RuntimeError(r)
        return r


class N(Node):
    def __init__(self):
        super().__init__("grasp_phys"); self.js = None; self.trace = None
        # 2026-11-11 力度感測：/ur5e/gripper_effort＝[sim_t, 左角, 右角, 左力矩, 右力矩]（llm_label/ros2/gripper_effort_plugin.py）；trace 非 None 時全部記錄
        self.create_subscription(Float64MultiArray, "/ur5e/gripper_effort", lambda m: self.trace is not None and self.trace.append([round(v, 5) for v in m.data]), 100)
        self.create_subscription(JointState, "/ur5e/joint_states", lambda m: setattr(self, "js", m), 10)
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
        r = h.get_result_async(); rclpy.spin_until_future_complete(self, r, timeout_sec=120)
        return r.result().result.error_code

    def arm_seg(self, seg, scale):
        pts = [[math.radians(v) for v in q] for q in seg["points"]]
        ts = [max(t * scale, 0.02 * (k + 1)) for k, t in enumerate(seg["times"])]
        return self.run(self.arm, J, pts, ts)

    def wait(self, sec):
        t0 = time.time()
        while time.time() - t0 < sec:
            rclpy.spin_once(self, timeout_sec=0.05)

    def detect_grip(self):
        """真實 Robotiq gOBJ 對應（2026-11-11 使用者「好」）：合爪指令送出後監看 /ur5e/gripper_effort，
        兩指角度在 STILL_S 內變化都 < STILL_EPS 且兩指馬達力矩都 ≥ TORQ_FRAC×可用上限：
          角度皆 < CLOSE_POS − END_EPS → "object"（未到底即停＝夾到物體）；任一 ≥ → "empty"（合到底）。
        DETECT_TIMEOUT 秒內未穩定 → "timeout"。回傳 (判定, 從開始監看起經過的模擬秒數)。只有 "object" 才抬起。"""
        if self.trace is None:
            raise RuntimeError("detect_grip 需要 trace 記錄中")
        i0 = len(self.trace); t0 = None
        while True:
            rclpy.spin_once(self, timeout_sec=0.05)
            rows = self.trace[i0:]
            if not rows:
                continue
            t0 = rows[0][0] if t0 is None else t0; now = rows[-1][0]
            if now - t0 > DETECT_TIMEOUT:
                return "timeout", round(now - t0, 3)
            win = [x for x in rows if x[0] >= now - STILL_S]
            if now - t0 < STILL_S or len(win) < 2:
                continue
            still = all(max(x[c] for x in win) - min(x[c] for x in win) < STILL_EPS for c in (1, 2))
            loaded = all(abs(win[-1][c]) >= TORQ_FRAC * win[-1][7] for c in (3, 4))
            if still and loaded:
                at_end = any(win[-1][c] >= CLOSE_POS - END_EPS for c in (1, 2))
                return ("empty" if at_end else "object"), round(now - t0, 3)

    def fingers(self):
        idx = {n: i for i, n in enumerate(self.js.name)}
        return [round(self.js.position[idx[g]], 4) for g in G]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int); ap.add_argument("--names", nargs="+"); ap.add_argument("--time-scale", type=float, default=3.0)
    ap.add_argument("--out", default=str(HERE / "grasp_phys_ros2.json")); ap.add_argument("--yaws", type=int, nargs="+")
    ap.add_argument("--obb"); ap.add_argument("--collision")
    a = ap.parse_args()
    R = [r for r in json.loads((HERE / "grasp_traj_export.json").read_text()) if r["graspable"] and r["traj"]]
    if a.names:
        R = [r for r in R if r["name"] in a.names]
    if a.obb and a.collision:
        raise RuntimeError("--obb 與 --collision 只能擇一")
    OBB = json.loads(Path(a.obb).read_text())["obb"] if a.obb else None
    COL = json.loads(Path(a.collision).read_text())["collision"] if a.collision else None
    if COL is not None:
        R = [r for r in R if r["name"] in COL]
    if OBB is not None:
        R = [r for r in R if r["name"] in OBB]
    if a.yaws:
        R = [r for r in R if r["yaw"] in a.yaws]
    R = R[:a.limit] if a.limit else R
    rclpy.init(); n = N(); sup = Sup()
    tq = n.create_publisher(Float64, "/ur5e/gripper_torque_limit", 10)
    for ac in (n.arm, n.grip):
        if not ac.wait_for_server(timeout_sec=30):
            sys.exit("找不到 follow_joint_trajectory action")
    tq.publish(Float64(data=TORQUE)); n.wait(0.3)
    out = []

    def spawn_col(name):
        if COL:
            c = COL[name]
            return dict(mbox=c["boxes"]) if c["kind"] == "mbox" else dict(obb={k: c[k] for k in ("size", "translation", "theta")})
        return dict(obb=OBB[name]) if OBB else {}
    for k, r in enumerate(R):
        T0 = time.time(); segs = r["traj"]
        if [s["kind"] for s in segs] != ["rrt", "cartesian", "gripper", "cartesian"]:
            raise RuntimeError(f"軌跡段落非預期：{[s['kind'] for s in segs]}")
        n.run(n.grip, G, [[0.0, 0.0]], [1.0]); n.run(n.arm, J, [[math.radians(v) for v in HOME]], [3.0])
        sup.cmd(cmd="spawn", name=r["name"], x=POS[0], y=POS[1], z=POS[2], yaw=math.radians(r["yaw"]), **spawn_col(r["name"]))
        p0 = sup.cmd(cmd="wait", sec=SETTLE)["pos"]
        e1 = n.arm_seg(segs[0], a.time_scale); e2 = n.arm_seg(segs[1], a.time_scale)
        p_before_close = sup.cmd(cmd="pose")["pos"]
        n.trace = []; ph = {}
        ph['close'] = len(n.trace)
        e3 = n.run(n.grip, G, [[CLOSE_POS, CLOSE_POS]], [1.0]); ph['detect'] = len(n.trace)
        grip, t_grip = n.detect_grip(); f_closed = n.fingers()
        # 2026-11-12 加（使用者「先用a」）：合爪判定後的接觸點與物體位姿，事後算接觸點到實物網格表面距離（夾在實物上或多出的碰撞框上）
        cts = sup.cmd(cmd="contacts"); pose_closed = sup.cmd(cmd="pose")
        e4 = None; ph['lift'] = len(n.trace)
        if grip == "object":
            e4 = n.arm_seg(segs[3], a.time_scale); ph['after_lift'] = len(n.trace); n.wait(HOLD)
        trace, n.trace = n.trace, None
        p1 = sup.cmd(cmd="pose")["pos"]; f_lift = n.fingers()
        dz = p1[2] - p0[2]; ok = grip == "object" and dz >= LIFT_OK
        n.run(n.grip, G, [[0.0, 0.0]], [1.0]); n.run(n.arm, J, [[math.radians(v) for v in HOME]], [5.0]); sup.cmd(cmd="remove")
        rec = dict(name=r["name"], yaw=r["yaw"], success=ok, dz=round(dz, 4), p0=p0, p_before_close=p_before_close, p1=p1,
                   spawn_offset=round(math.dist(p0[:2], POS[:2]), 4), push_before_close=round(math.dist(p0, p_before_close), 4),
                   grip_detect=grip, grip_detect_wait_s=t_grip, collision=COL[r["name"]]["kind"] if COL else ("obb" if OBB else "orig"), torque_limit=TORQUE,
                   close_finger_planned=r["close_finger"], fingers_closed=f_closed, fingers_after_lift=f_lift,
                   error_codes=[e1, e2, e3, e4], contacts_closed=dict(robot=cts["robot"], object=cts["object"], pos=pose_closed["pos"], rot=pose_closed["rot"]), time_scale=a.time_scale, effort_trace=trace, effort_phase_index=ph, t=round(time.time() - T0, 1))
        out.append(rec)
        print(f"[{k + 1}/{len(R)}] {r['name']:28s} yaw {r['yaw']:3d} 判定={grip} 成功={ok} 抬升 {dz * 100:.1f} cm  合爪前被推動 {rec['push_before_close'] * 100:.1f} cm  "
              f"手指 {f_closed}（規劃 {r['close_finger']:.3f}）  ({rec['t']}s)", flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"成功 {sum(x['success'] for x in out)}/{len(out)}")
    rclpy.shutdown()


if __name__ == "__main__":
    main()
