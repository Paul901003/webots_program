#!/usr/bin/env python3
"""real_jog_urscript.py — R3b 改用使用者實驗室範例的控制方式（使用者 2026-12-10「我已經給你程式了」）。★ 新檔。
依據：使用者 12-09 上傳的 UR_connect_test.py（socket 30003 收即時封包、送 URScript movej/movel）與 UR_function.py（IP $UR_IP）。
不用 ROS、不用 docker、只用 Python 標準庫，在 3090 主機直接跑。
- 讀關節：30003 即時封包，q_actual 在 bytes 252:300（6 個 big-endian double，弧度）；範例讀 TCP 位姿用 444:492，同一封包格式。
- 動作：送 URScript `movej([...], a=0.1, v=0.1)`（rad/s²、rad/s；範例 v=0.5，這裡放慢）。
- 到位判定：每 0.1 s 讀一次，六軸與目標差都 < 0.1° 且連續 5 次不變 → 到位；30 s 內沒到位 → 送 stopj(2.0) 並停。
- 每段送出前等 Enter（Ctrl-C 取消，不在 docker 內，訊號直接到本程式）。
  --mode wrist3：q0 → wrist_3 +deg（預設 5°，限 0–10°）→ 回 q0。
輸出 llm_label/real_robot/runs/real_<tag>.json（已存在 raise）。⚠ 含實驗室 IP：只在本機 commit，不 push。
用法（3090 主機）：python3 real_jog_urscript.py --mode wrist3 --tag r3b1u
"""
import os
import argparse
import datetime
import json
import math
import socket
import struct
import sys
import time
from pathlib import Path

UR_IP = os.environ.get("UR_IP") or sys.exit("請先設定環境變數 UR_IP（手臂控制器 IP），例如：UR_IP=<ip> python3 ...")
PORT = 30003
TOL_DEG = 0.1
TIMEOUT_S = 30.0
A, V = 0.1, 0.1
OUT_DIR = Path(__file__).resolve().parent / "runs"


def read_q():
    with socket.create_connection((UR_IP, PORT), timeout=5) as s:
        head = b""
        while len(head) < 4:
            head += s.recv(4 - len(head))
        n = struct.unpack("!i", head)[0]
        body = head
        while len(body) < n:
            chunk = s.recv(n - len(body))
            if not chunk:
                raise RuntimeError("30003 連線中斷")
            body += chunk
    if n < 300:
        raise RuntimeError(f"封包長度 {n} < 300")
    return list(struct.unpack("!6d", body[252:300])), n


def send_script(txt):
    with socket.create_connection((UR_IP, PORT), timeout=5) as s:
        s.sendall(txt.encode("utf-8"))


def move_and_wait(q_target, log):
    txt = f"def r3b():\n  movej([{', '.join(f'{x:.6f}' for x in q_target)}], a={A}, v={V})\nend\n"
    t0 = time.time(); send_script(txt)
    traj = []; stable = 0; prev = None
    while True:
        q, _ = read_q(); t = time.time() - t0
        traj.append([round(t, 3)] + [round(x, 6) for x in q])
        err = max(abs(math.degrees(a - b)) for a, b in zip(q, q_target))
        if err < TOL_DEG and prev is not None and max(abs(a - b) for a, b in zip(q, prev)) < 1e-5:
            stable += 1
        else:
            stable = 0
        prev = q
        if stable >= 5:
            return dict(ok=True, t_exec=round(t, 3), end_err_deg=round(err, 4), script=txt, traj=traj)
        if t > TIMEOUT_S:
            send_script("stopj(2.0)\n")
            return dict(ok=False, t_exec=round(t, 3), end_err_deg=round(err, 4), script=txt, traj=traj, note="逾時，已送 stopj(2.0)")
        time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["wrist3"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--deg", type=float, default=5.0)
    a = ap.parse_args()
    if not (0 < abs(a.deg) <= 10):
        raise ValueError("角度限制在 0–10°")
    out = OUT_DIR / f"real_{a.tag}.json"
    if out.exists():
        raise FileExistsError(out)
    log = []; q0 = None; ok = False; n = None
    try:
        q0, n = read_q()
        q0d = [math.degrees(x) for x in q0]
        print(f"封包長度 {n}；目前姿勢（度）{[round(v, 2) for v in q0d]}", flush=True)
        q1 = list(q0); q1[5] += math.radians(a.deg)
        for name, qt in [("wrist3+", q1), ("back", q0)]:
            print(f"== 段 {name}：→ {[round(math.degrees(v), 2) for v in qt]}", flush=True)
            input("確認急停在手邊、工作區淨空、教導器速度 10%，按 Enter 送出（Ctrl-C 取消）…\n")
            r = move_and_wait(qt, log); r["seg"] = name
            print({k: v for k, v in r.items() if k not in ("traj", "script")}, flush=True)
            log.append(r)
            if not r["ok"]:
                raise RuntimeError(f"段 {name} 未到位")
        ok = True
    except (Exception, KeyboardInterrupt) as ex:
        log.append(dict(error=f"{type(ex).__name__}: {ex}")); print(f"[FAIL] {type(ex).__name__}: {ex}", flush=True)
    finally:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(ok=ok, mode=a.mode, packet_len=n, q0_deg=None if q0 is None else [round(math.degrees(x), 4) for x in q0], segments=log,
                                       build_meta=dict(script="llm_label/real_robot/real_jog_urscript.py",
                                                       spec="llm_label/experiments/e2e_single_session_20261209/SPEC_stage5_real_robot.md",
                                                       basis="使用者 12-09 上傳 UR_connect_test.py / UR_function.py",
                                                       built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
                                                       ip=UR_IP, port=PORT, a=A, v=V, tol_deg=TOL_DEG, timeout_s=TIMEOUT_S, deg=a.deg, argv=sys.argv)),
                                  indent=1, ensure_ascii=False))
        print(f"→ {out}（ok={ok}）", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
