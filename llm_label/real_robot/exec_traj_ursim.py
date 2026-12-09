#!/usr/bin/python3.12
"""exec_traj_ursim.py — 把檢查器存下的一條軌跡送到 UR 驅動（URSim）執行並記錄（SPEC_ursim_exec.md §3–§4；使用者 2026-11-26「好」）。★ 新檔。
只送手臂段（rrt、cartesian）；gripper 段不送（不接夾爪），只記「此處應開／合爪到 x」。
- 角度：存檔為度 → 弧度；joint 順序＝URDF／grasp_phys_ros2.J（shoulder_pan … wrist_3）。
- 時間：與 Webots 物理模擬同一公式（grasp_phys_ros2.arm_seg）：t' = max(t × SCALE, 0.02 × (k+1))，SCALE 預設 3.0＝plan_exec_phys.TIME_SCALE。
- 起點：先從目前姿勢以單點移到第一段第一點（--start-time 秒）。URSim 裡沒有障礙物所以不做碰撞檢查；⚠ 實機不可照用。
- 每段一個 FollowJointTrajectory goal，等結果再送下一段；--confirm 時每段送出前等 Enter。
記錄（輸出 llm_label/real_robot/runs/ursim_<tag>.json，已存在 raise）：每段 error_code、實際執行秒數 vs 指令秒數、
  段末實際關節角 vs 指令末點最大差（度）、段內實際 vs 指令（時間線性內插）最大差（度）；全程 /joint_states。
用法（容器內、已 source ROS 與 ros2_ws）：
  exec_traj_ursim.py --task data/eval/llm_label_plan_formal_pp_v5c/nb3_scene0141/00c38940f3986d4c.json --round 1 --tag <tag>
"""
import argparse
import datetime
import hashlib
import json
import math
import socket
import sys
import time
from pathlib import Path

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory
from builtin_interfaces.msg import Duration

REPO = Path(__file__).resolve().parents[2]
J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
ACTION = "/scaled_joint_trajectory_controller/follow_joint_trajectory"


def dur(t):
    s = int(t); return Duration(sec=s, nanosec=int(round((t - s) * 1e9)))


class Exec(Node):
    def __init__(self):
        super().__init__("exec_traj_ursim")
        self.js = []                         # (wall t, [6 rad])
        self.create_subscription(JointState, "/joint_states", self.on_js, 50)
        self.ac = ActionClient(self, FollowJointTrajectory, ACTION)

    def on_js(self, m):
        d = dict(zip(m.name, m.position))
        if all(n in d for n in J):
            self.js.append((time.time(), [d[n] for n in J]))

    def spin_for(self, sec):
        t0 = time.time()
        while time.time() - t0 < sec:
            rclpy.spin_once(self, timeout_sec=0.02)

    def current(self, timeout=10.0):
        t0 = time.time(); n0 = len(self.js)
        while len(self.js) == n0:
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.time() - t0 > timeout:
                raise RuntimeError("收不到 /joint_states")
        return self.js[-1][1]

    def send(self, pts_rad, ts):
        g = FollowJointTrajectory.Goal(); g.trajectory.joint_names = J
        g.trajectory.points = [JointTrajectoryPoint(positions=list(p), time_from_start=dur(t)) for p, t in zip(pts_rad, ts)]
        fut = self.ac.send_goal_async(g)
        while not fut.done():
            rclpy.spin_once(self, timeout_sec=0.02)
        gh = fut.result()
        if not gh.accepted:
            return dict(accepted=False)
        t_acc = time.time(); i0 = len(self.js)
        rf = gh.get_result_async()
        while not rf.done():
            rclpy.spin_once(self, timeout_sec=0.02)
        t_end = time.time(); res = rf.result().result
        self.spin_for(0.3)                   # 收段末狀態
        rows = self.js[i0:]
        last = self.js[-1][1]
        end_err = max(abs(math.degrees(a - b)) for a, b in zip(last, pts_rad[-1]))
        path_err = 0.0
        for tw, q in rows:
            if tw > t_end:
                break
            tr = tw - t_acc
            if tr <= ts[0]:
                continue                     # 第一點之前控制器從目前位置內插，指令未定義
            k = next((i for i in range(1, len(ts)) if ts[i] >= tr), None)
            if k is None:
                ref = pts_rad[-1]
            else:
                a = (tr - ts[k - 1]) / (ts[k] - ts[k - 1])
                ref = [p0 + a * (p1 - p0) for p0, p1 in zip(pts_rad[k - 1], pts_rad[k])]
            path_err = max(path_err, max(abs(math.degrees(x - y)) for x, y in zip(q, ref)))
        return dict(accepted=True, error_code=int(res.error_code), error_string=res.error_string, t_cmd=ts[-1], t_exec=round(t_end - t_acc, 3),
                    end_err_deg=round(end_err, 4), path_err_deg=round(path_err, 4), n_js=len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--round", type=int, default=1); ap.add_argument("--tag", required=True)
    ap.add_argument("--scale", type=float, default=3.0); ap.add_argument("--start-time", type=float, default=10.0)
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args()
    out = REPO / "llm_label" / "real_robot" / "runs" / f"ursim_{a.tag}.json"
    if out.exists():
        raise FileExistsError(out)
    tp = REPO / a.task; raw = tp.read_bytes(); T = json.loads(raw)["task"]
    r = T["rounds"][a.round - 1]
    if not (r["executable"] and r["correct"]):
        raise RuntimeError(f"第 {a.round} 輪不是可執行且正確的計畫")
    traj = r["check_o"]["trajectory"]
    rclpy.init(); nd = Exec()
    log = []
    try:
        if not nd.ac.wait_for_server(timeout_sec=15.0):
            raise RuntimeError(f"找不到 action server {ACTION}")
        q0 = nd.current()
        first = next(g for s in traj for g in s["segments"] if g["kind"] in ("rrt", "cartesian"))
        p0 = [math.radians(v) for v in first["points"][0]]
        print(f"目前 {[round(math.degrees(x), 2) for x in q0]} → 起點 {first['points'][0]}（{a.start_time} s）", flush=True)
        if a.confirm:
            input("Enter 送出起點移動…")
        e = nd.send([p0], [a.start_time]); e.update(step="start", kind="move_to_start"); log.append(e); print(e, flush=True)
        if not e.get("accepted") or e["error_code"] != 0:
            raise RuntimeError("移到起點失敗")
        for s in traj:
            for i, g in enumerate(s["segments"]):
                if g["kind"] == "gripper":
                    msg = f"{s['action']} 段{i}：此處應{'合' if g['finger_to'] > g['finger_from'] else '開'}爪到 {g['finger_to']:.3f}（未送）"
                    print(msg, flush=True); log.append(dict(step=s["step"], action=s["action"], seg=i, kind="gripper", skipped=True, note=msg)); continue
                if g["kind"] not in ("rrt", "cartesian"):
                    raise RuntimeError(f"未知段落 {g['kind']}")
                pts = [[math.radians(v) for v in q] for q in g["points"]]
                ts = [max(t * a.scale, 0.02 * (k + 1)) for k, t in enumerate(g["times"])]
                print(f"{s['action']} 段{i} {g['kind']}：{len(pts)} 點、{ts[-1]:.2f} s，末點 {[round(v, 2) for v in g['points'][-1]]}", flush=True)
                if a.confirm:
                    input("Enter 送出…")
                e = nd.send(pts, ts); e.update(step=s["step"], action=s["action"], seg=i, kind=g["kind"]); log.append(e); print(e, flush=True)
                if not e.get("accepted") or e["error_code"] != 0:
                    raise RuntimeError(f"段落失敗：{e}")
        ok = True
    except Exception as ex:
        ok = False; log.append(dict(error=f"{type(ex).__name__}: {ex}")); print(f"[FAIL] {ex}", flush=True)
    finally:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(ok=ok, segments=log, joint_states=[[round(t, 4)] + [round(x, 6) for x in q] for t, q in nd.js],
                                       build_meta=dict(script="llm_label/real_robot/exec_traj_ursim.py", spec="llm_label/experiments/task_design_20261115/SPEC_ursim_exec.md",
                                                       built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
                                                       task_file=a.task, task_sha256=hashlib.sha256(raw).hexdigest(), round=a.round, key=T["key"],
                                                       instruction=T["instruction"], scale=a.scale, start_time=a.start_time, action=ACTION, joints=J,
                                                       confirm=a.confirm, argv=sys.argv)), indent=1, ensure_ascii=False))
        print(f"→ {out}（ok={ok}）", flush=True)
        nd.destroy_node(); rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
