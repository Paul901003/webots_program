#!/usr/bin/python3.12
"""real_jog.py — R3b：實體 UR5e 第一次動（SPEC_stage5_real_robot.md §4 R3、§8；使用者 2026-12-10「在實機旁邊了 照建議」）。★ 新檔。
兩種模式（每段送出前一律等 Enter，不可關閉）：
  --mode wrist3 ：讀目前姿勢 q0 → 只改 wrist_3 +deg（預設 5°）→ 回 q0。兩段各 --time 秒（預設 10）。
  --mode home   ：目前姿勢 → HOME（e2e_capture.py:38 的 [0,-90,90,-90,-90,0] 度）。秒數＝max(--time, 最大關節差 / 10°/s)。
送軌跡沿用 exec_traj_ursim.Exec（同一 action /scaled_joint_trajectory_controller/follow_joint_trajectory、同一誤差算法）。
判定：每段 error_code 0 且段末誤差 < 1°，否則停（不重試、不 fallback）。
⚠ 沒有碰撞檢查：home 模式送出前印出每軸角度差，由現場的人確認路徑淨空。
輸出 llm_label/real_robot/runs/real_<tag>.json（已存在 raise）。
用法（容器內，由 real_r3b_run.sh 呼叫）：real_jog.py --mode wrist3 --tag r3b1
"""
import argparse
import datetime
import json
import math
import socket
import sys
from pathlib import Path

import rclpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exec_traj_ursim import Exec, ACTION, J  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HOME_DEG = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]   # e2e_capture.py:38
END_TOL_DEG = 1.0
HOME_MAX_SPEED_DEG_S = 10.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["wrist3", "home"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--deg", type=float, default=5.0)
    ap.add_argument("--time", type=float, default=10.0)
    a = ap.parse_args()
    if a.mode == "wrist3" and not (0 < abs(a.deg) <= 10):
        raise ValueError("wrist3 角度限制在 0–10°")
    out = REPO / "llm_label" / "real_robot" / "runs" / f"real_{a.tag}.json"
    if out.exists():
        raise FileExistsError(out)
    rclpy.init(); nd = Exec()
    log = []; q0 = None; ok = False
    try:
        if not nd.ac.wait_for_server(timeout_sec=15.0):
            raise RuntimeError(f"找不到 action server {ACTION}")
        q0 = nd.current()
        q0d = [math.degrees(x) for x in q0]
        print(f"目前姿勢（度）{[round(v, 2) for v in q0d]}", flush=True)
        if a.mode == "wrist3":
            q1d = list(q0d); q1d[5] += a.deg
            plan = [("wrist3+", q1d, a.time), ("back", q0d, a.time)]
        else:
            dmax = max(abs(h - c) for h, c in zip(HOME_DEG, q0d))
            t = max(a.time, dmax / HOME_MAX_SPEED_DEG_S)
            print("各軸差（度）" + ", ".join(f"{n}:{h - c:+.2f}" for n, h, c in zip(J, HOME_DEG, q0d)), flush=True)
            plan = [("home", HOME_DEG, round(t, 2))]
        for name, qd, t in plan:
            print(f"== 段 {name}：→ {[round(v, 2) for v in qd]}，{t} s", flush=True)
            input("確認急停在手邊、工作區淨空、教導器速度 10%，按 Enter 送出（Ctrl-C 取消）…")
            e = nd.send([[math.radians(v) for v in qd]], [t]); e.update(seg=name, target_deg=[round(v, 4) for v in qd])
            log.append(e); print(e, flush=True)
            if not e.get("accepted") or e["error_code"] != 0 or e["end_err_deg"] >= END_TOL_DEG:
                raise RuntimeError(f"段 {name} 未通過：{e}")
        ok = True
    except (Exception, KeyboardInterrupt) as ex:
        log.append(dict(error=f"{type(ex).__name__}: {ex}")); print(f"[FAIL] {type(ex).__name__}: {ex}", flush=True)
    finally:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(ok=ok, mode=a.mode, q0_deg=None if q0 is None else [round(math.degrees(x), 4) for x in q0], segments=log,
                                       joint_states=[[round(t, 4)] + [round(x, 6) for x in q] for t, q in nd.js],
                                       build_meta=dict(script="llm_label/real_robot/real_jog.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_stage5_real_robot.md",
                                                       built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
                                                       deg=a.deg, time=a.time, home_deg=HOME_DEG, end_tol_deg=END_TOL_DEG, action=ACTION, joints=J, argv=sys.argv)),
                                  indent=1, ensure_ascii=False))
        print(f"→ {out}（ok={ok}）", flush=True)
        nd.destroy_node(); rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
