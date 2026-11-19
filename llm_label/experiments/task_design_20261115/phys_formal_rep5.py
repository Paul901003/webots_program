#!/usr/bin/python3
"""phys_formal_rep5.py — 正式題目 v3 物理模擬，每輪新開 Webots（grasp_webots_launch.py）、跑完關掉（使用者 2026-11-19「好」）。★ 新檔。
照 sayplan_nl_20261111/phys_rep5_run.py（啟動檔、ROS_DOMAIN_ID=62、WEBOTS_GUI=0、就緒判定＝三個 controller「Configured and activated」）：
  每輪：確認沒有殘留 webots-bin → 啟動 → phys_formal_sync.py --fast --lift-check --out <tag>_r<k>.json [--keys …] → 關掉 → phys_formal_report.py。
用法：phys_formal_rep5.py --tag subset6 --rounds 1 --keys k1,k2,…   （小子集）
      phys_formal_rep5.py --tag full --rounds 5                        （全量 494 題）
未完成的輪用 --resume 接續（同 phys_rep5_run.py）；log 在 phys_formal_runs/logs/。
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "experiments" / "sayplan_nl_20261111"
sys.path.insert(0, str(OLD))
import phys_repro_run as R   # noqa: E402  (ENV、PRE、stop)

RUNS = HERE / "phys_formal_runs"
LOGS = RUNS / "logs"
LAUNCH = R.REPO / "llm_label/ros2/grasp_webots_launch.py"


def no_webots():
    if subprocess.run(["pgrep", "-x", "webots-bin"], capture_output=True).returncode == 0:
        raise RuntimeError("已有 webots-bin 在跑（不沿用、不自動關）")


def launch(tag):
    log = LOGS / f"{tag}_launch.log"
    if log.exists():
        log = LOGS / f"{tag}_launch_{int(time.time())}.log"
    p = subprocess.Popen(["bash", "-c", R.PRE + "exec ros2 launch " + str(LAUNCH)], env=R.ENV, stdout=open(log, "w"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 180:
        s = log.read_text()
        if all(f"Configured and activated {c}" in s for c in ("joint_state_broadcaster", "arm_controller", "gripper_controller")):
            return p
        if p.poll() is not None:
            break
        time.sleep(1)
    R.stop(p); raise RuntimeError(f"{tag} launch 未就緒，見 {log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--rounds", type=int, required=True); ap.add_argument("--keys")
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    for k in range(a.rounds):
        out = RUNS / f"{a.tag}_r{k}.json"
        done = out.exists() and json.loads(out.read_text())["build_meta"].get("complete")
        if not done:
            no_webots()
            p = launch(f"{a.tag}_r{k}")
            try:
                cmd = ["./phys_formal_sync.py", "--fast", "--lift-check", "--out", out.name] + (["--keys", a.keys] if a.keys else []) + \
                      (["--resume"] if out.exists() else [])
                with open(LOGS / f"{a.tag}_r{k}_stdout.log", "a") as lg:
                    r = subprocess.run(["bash", "-c", R.PRE + " ".join(f"'{c}'" for c in cmd)], cwd=HERE, env=R.ENV, stdout=lg, stderr=subprocess.STDOUT)
                if r.returncode != 0:
                    raise RuntimeError(f"{a.tag}_r{k} 失敗，見 {LOGS / f'{a.tag}_r{k}_stdout.log'}")
            finally:
                R.stop(p)
                time.sleep(2)
                if subprocess.run(["pgrep", "-x", "webots-bin"], capture_output=True).returncode == 0:
                    print(f"[WARN] {a.tag}_r{k} 關閉後仍有 webots-bin", flush=True)
                else:
                    print(f"{a.tag}_r{k}：Webots 已關閉", flush=True)
        if not json.loads(out.read_text())["build_meta"].get("complete"):
            raise RuntimeError(f"{out} 未完成")
        rep = subprocess.run(["/home/cho/.pyenv/versions/webots_visual_hull/bin/python3", "phys_formal_report.py", str(out)], cwd=HERE,
                             capture_output=True, text=True)
        if rep.returncode != 0:
            raise RuntimeError(f"{a.tag}_r{k} report 失敗：{rep.stderr[-800:]}")
        print(f"{a.tag}_r{k}", rep.stdout.strip().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
