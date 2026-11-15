#!/usr/bin/python3
"""phys_repro_run.py — 同一條軌跡在 Webots 重跑結果不一致：原因實驗（使用者 2026-11-15「好」）。⚠ 題目設計不夠嚴謹，暫時驗證。
題目：stkb6_scene0245#0，軌跡＝recheck_qwen_round_official_full358.json（官方尺寸 IK 版）。執行＝phys_repro_trace.py（--lift-check --fast，同物理驗證）。
條件（每條件 N 次；「重新載入」＝每次重新啟動整個 ros2 launch＋Webots）：
  C0 同一程序連跑、同步、不重設           （對照：預期會不一致，11/13 已見）
  C1 每次重新載入、同步                    （拿掉 A 起始狀態殘留＋大部分 B 時序）
  C2 同一程序連跑、同步、每次 reset_robot （只拿掉 A）
  C3 每次重新載入、不同步                  （拿掉 A、保留 B）
  C4 每次重新載入、同步、HOME shoulder_pan＋4.5e-5 rad（1 次；C1 若完全一致，看此小擾動是否改變結果）
啟動檔：llm_label/ros2/grasp_webots_reset_launch.py（ROS_DOMAIN_ID=62、WEBOTS_GUI=0）。輸出：phys_repro_0245/<條件>_<i>.json（＋ _trace.json）；已存在則 raise。
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "phys_repro_0245"
TASK, SRC, N = "stkb6_scene0245:0", "recheck_qwen_round_official_full358.json", 5
ENV = dict(os.environ, ROS_DOMAIN_ID="62", PYENV_VERSION="system", WEBOTS_GUI="0")
PRE = "source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash && "


def launch(tag):
    log = OUT / f"{tag}_launch.log"
    p = subprocess.Popen(["bash", "-c", PRE + "exec ros2 launch " + str(REPO / "llm_label/ros2/grasp_webots_reset_launch.py")],
                         env=ENV, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 180:
        s = log.read_text()
        if all(f"Configured and activated {c}" in s for c in ("joint_state_broadcaster", "arm_controller", "gripper_controller")):
            return p
        if p.poll() is not None:
            break
        time.sleep(1)
    stop(p); raise RuntimeError(f"{tag} launch 未就緒，見 {log}")


def stop(p):
    try:
        os.killpg(p.pid, signal.SIGINT); p.wait(timeout=30)
    except Exception:
        os.killpg(p.pid, signal.SIGKILL); p.wait(timeout=10)
    t0 = time.time()
    while time.time() - t0 < 30 and subprocess.run(["pgrep", "-x", "webots-bin"], capture_output=True).returncode == 0:
        time.sleep(1)
    if subprocess.run(["pgrep", "-x", "webots-bin"], capture_output=True).returncode == 0:
        raise RuntimeError("webots-bin 未結束")


def run(tag, n_tasks, extra):
    out, tr = OUT / f"{tag}.json", OUT / f"{tag}_trace.json"
    if out.exists():
        raise RuntimeError(f"{out} 已存在")
    cmd = ["./phys_repro_trace.py", "--fast", "--lift-check", "--traj-src", SRC, "--out", str(out.relative_to(HERE)),
           "--tasks"] + [TASK] * n_tasks + extra + ([] if "--nosync" in extra else ["--trace", str(tr)])
    r = subprocess.run(["bash", "-c", PRE + " ".join(cmd)], cwd=HERE, env=ENV, capture_output=True, text=True)
    (OUT / f"{tag}_stdout.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"{tag} 失敗：{r.stderr[-800:]}")
    print(tag, [l for l in r.stdout.splitlines() if l.startswith("[")], flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    conds = sys.argv[1:] or ["C0", "C1", "C2", "C3", "C4"]
    if subprocess.run(["pgrep", "-x", "webots-bin"], capture_output=True).returncode == 0:
        raise RuntimeError("已有 webots-bin 在跑，先關掉")
    for c in conds:
        if c in ("C0", "C2"):
            p = launch(c)
            try:
                run(c, N, ["--reset"] if c == "C2" else [])
            finally:
                stop(p)
        else:
            for i in range(1 if c == "C4" else N):
                p = launch(f"{c}_{i}")
                try:
                    run(f"{c}_{i}", 1, {"C1": [], "C3": ["--nosync"], "C4": ["--perturb-rad", "4.5e-5"]}[c])
                finally:
                    stop(p)


if __name__ == "__main__":
    main()
