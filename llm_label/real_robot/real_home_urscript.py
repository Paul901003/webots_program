#!/usr/bin/env python3
"""real_home_urscript.py — R3b-2：實機移到模擬 HOME 的手臂形狀（使用者 2026-12-10「可不可以就移動到模擬器的home」）。★ 新檔。
HOME＝e2e_capture.py:38 [0,-90,90,-90,-90,0] 度。分兩段，每段前等 Enter：
  段 1 shape：底座 shoulder_pan 不動，其餘 5 軸移到 HOME 值（手肘由負轉正，會經過手臂伸直朝上）。
  段 2 pan  ：只轉底座到 --pan（預設不做；要給 --pan 才送）。
送法沿用 real_jog_urscript_v2（socket 30003 URScript movej、讀 q_actual、到位＝六軸差 < 0.1° 連續 5 次），
只把速度、加速度、逾時改成本檔參數（預設 v=0.5 rad/s、a=0.5 rad/s²＝使用者範例 UR_connect_test.py 的 v；逾時 300 s）。
輸出 llm_label/real_robot/runs/real_<tag>.json（已存在 raise）。⚠ 含實驗室 IP（經 v2）：只在本機 commit，不 push。
用法（3090 主機）：python3 real_home_urscript.py --tag r3b2
"""
import argparse
import datetime
import json
import math
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_jog_urscript_v2 as U  # noqa: E402

HOME_DEG = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]   # e2e_capture.py:38


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--v", type=float, default=0.5)
    ap.add_argument("--a", type=float, default=0.5)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--pan", type=float, default=None, help="段 2 底座目標（度）；不給就不做段 2")
    a = ap.parse_args()
    if a.v > 0.5 or a.a > 0.5:
        raise ValueError("v、a 上限 0.5（使用者範例值）")
    U.A, U.V, U.TIMEOUT_S = a.a, a.v, a.timeout
    out = U.OUT_DIR / f"real_{a.tag}.json"
    if out.exists():
        raise FileExistsError(out)
    log = []; q0 = None; ok = False
    try:
        q0, n = U.read_q()
        q0d = [math.degrees(x) for x in q0]
        print(f"封包長度 {n}；目前姿勢（度）{[round(v, 2) for v in q0d]}", flush=True)
        q1d = [q0d[0]] + HOME_DEG[1:]
        plan = [("shape", q1d)]
        if a.pan is not None:
            plan.append(("pan", [a.pan] + HOME_DEG[1:]))
        for name, qd in plan:
            cur = [math.degrees(x) for x in U.read_q()[0]]
            print(f"== 段 {name}：→ {[round(v, 2) for v in qd]}", flush=True)
            print("   各軸差（度）" + ", ".join(f"{t - c:+.2f}" for t, c in zip(qd, cur)), flush=True)
            input("確認急停在手邊、手臂周圍與正上方淨空、教導器速度 10%，按 Enter 送出（Ctrl-C 取消）…\n")
            r = U.move_and_wait([math.radians(v) for v in qd], log); r["seg"] = name
            print({k: v for k, v in r.items() if k not in ("traj", "script")}, flush=True)
            log.append(r)
            if not r["ok"]:
                raise RuntimeError(f"段 {name} 未到位")
        ok = True
    except (Exception, KeyboardInterrupt) as ex:
        log.append(dict(error=f"{type(ex).__name__}: {ex}")); print(f"[FAIL] {type(ex).__name__}: {ex}", flush=True)
    finally:
        U.OUT_DIR.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(ok=ok, q0_deg=None if q0 is None else [round(math.degrees(x), 4) for x in q0], segments=log,
                                       build_meta=dict(script="llm_label/real_robot/real_home_urscript.py", uses="real_jog_urscript_v2.py",
                                                       spec="llm_label/experiments/e2e_single_session_20261209/SPEC_stage5_real_robot.md",
                                                       built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
                                                       home_deg=HOME_DEG, v=a.v, a=a.a, timeout_s=a.timeout, pan=a.pan, tol_deg=U.TOL_DEG, argv=sys.argv)),
                                  indent=1, ensure_ascii=False))
        print(f"→ {out}（ok={ok}）", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
