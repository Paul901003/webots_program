#!/usr/bin/python3
"""plan_exec_phys_sync.py — plan_exec_phys.py 的「同步步進」版（2026-11-13 使用者「試試看」「好」：修重跑結果不一致）。
問題（已量）：plan_exec_phys.py 每段 goal 由 Python 依牆鐘送出，header.stamp=0 → 控制器「收到即開始」；模擬不等程式，
  同一路徑重跑時各段起點的模擬時間差 1–2 步（0.016–0.032 s），stkb6_scene0245#0 時間相同的兩次結果相同、差 2 步的一次結果不同。
做法（流程、判定、輸出欄位全部沿用 plan_exec_phys.py，只替換三個動作）：
  Supervisor manual 模式（LABSUP 為同步 controller：不 step 模擬即停），模擬只在 wait 指令時前進；
  run  ：送 goal → 每次牆鐘等 WALL_S（模擬停著，讓訊息送達）→ 未接受則前進 1 步 → 接受後前進「路徑最後時間」→ 每次前進 1 步並牆鐘等 WALL_S 直到結果回來。
  wait ：前進指定模擬秒數再牆鐘等 WALL_S 收訊息（原為牆鐘等待）。
  detect_grip：判定規則與 grasp_phys_ros2.N.detect_grip 相同（STILL_S、STILL_EPS、TORQ_FRAC、END_EPS、DETECT_TIMEOUT），
    改為每前進 1 步、牆鐘等 WALL_S 後再讀 trace 判一次。
WALL_S（0.03 s）是我們的選擇：模擬停著時讓 ROS2 訊息送達的牆鐘等待，不影響模擬時間。
用法同 plan_exec_phys.py（--tasks、--out、--fast、--resume）；build_meta 另記 sync=True。
"""
import sys
import time
from pathlib import Path

import rclpy
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grasp_phys_ros2 as GP  # noqa: E402

TS, WALL_S = 0.016, 0.03
_SUP = []


class SyncSup(GP.Sup):
    """單一連線；建立時開 manual 模式。"""
    def __init__(self, port=5578):
        super().__init__(port); _SUP.append(self); self.cmd(cmd="manual", on=True)


def _spin(nd, sec):
    t0 = time.time()
    while time.time() - t0 < sec:
        rclpy.spin_once(nd, timeout_sec=0.005)


def _step(nd, sec=TS):
    _SUP[0].cmd(cmd="wait", sec=sec); _spin(nd, WALL_S)


def run(self, ac, names, pts, times):
    g = FollowJointTrajectory.Goal(); g.trajectory.joint_names = names
    for q, t in zip(pts, times):
        p = JointTrajectoryPoint(); p.positions = [float(v) for v in q]; p.time_from_start = GP.dur(t); g.trajectory.points.append(p)
    f = ac.send_goal_async(g); _spin(self, WALL_S)
    for _ in range(500):
        if f.done():
            break
        _step(self)
    h = f.result()
    if h is None or not h.accepted:
        raise RuntimeError("軌跡未被接受")
    r = h.get_result_async()
    _step(self, max(times))
    for _ in range(5000):
        if r.done():
            break
        _step(self)
    if not r.done():
        raise RuntimeError("軌跡逾時未完成")
    return r.result().result.error_code


def wait(self, sec):
    _step(self, sec)


def detect_grip(self):
    if self.trace is None:
        raise RuntimeError("detect_grip 需要 trace 記錄中")
    i0 = len(self.trace); t0 = None
    for _ in range(100000):
        _step(self)
        rows = self.trace[i0:]
        if not rows:
            continue
        t0 = rows[0][0] if t0 is None else t0; now = rows[-1][0]
        if now - t0 > GP.DETECT_TIMEOUT:
            return "timeout", round(now - t0, 3)
        win = [x for x in rows if x[0] >= now - GP.STILL_S]
        if now - t0 < GP.STILL_S or len(win) < 2:
            continue
        still = all(max(x[c] for x in win) - min(x[c] for x in win) < GP.STILL_EPS for c in (1, 2))
        loaded = all(abs(win[-1][c]) >= GP.TORQ_FRAC * win[-1][7] for c in (3, 4))
        if still and loaded:
            at_end = any(win[-1][c] >= GP.CLOSE_POS - GP.END_EPS for c in (1, 2))
            return ("empty" if at_end else "object"), round(now - t0, 3)
    raise RuntimeError("detect_grip 迴圈上限")


GP.N.run, GP.N.wait, GP.N.detect_grip = run, wait, detect_grip
GP.Sup = SyncSup

import plan_exec_phys as PE  # noqa: E402

PE.Sup = SyncSup
_meta0 = PE._meta


def _meta(n, fast):
    m = _meta0(n, fast); m.update(script=Path(__file__).name, base_script="plan_exec_phys.py", sync=True, step_s=TS, wall_wait_s=WALL_S); return m


PE._meta = _meta

if __name__ == "__main__":
    PE.main()
