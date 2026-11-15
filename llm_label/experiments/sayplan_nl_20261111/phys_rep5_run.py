#!/usr/bin/python3
"""phys_rep5_run.py — 官方尺寸 341 題物理驗證，同步版各跑 5 輪（使用者 2026-11-15「好」）。⚠ 題目設計不夠嚴謹，暫時驗證。
目的：每題同一條軌跡重跑 5 次，看成敗是否穩定；報告每題成功比例與不穩定題數（原 plan_exec_phys_round_official.json 每題只跑 1 次）。
每輪：重新啟動 llm_label/ros2/grasp_webots_launch.py（原 supervisor，同原物理驗證；ROS_DOMAIN_ID=62、WEBOTS_GUI=0）→
  plan_exec_phys_sync.py --fast --lift-check --traj-src recheck_qwen_round_official_full358.json（其餘參數同原驗證 build_meta）
  → plan_exec_phys_round_official_sync_r<k>.json → plan_exec_phys_report.py 判成功（completed ∧ A–B 接觸 ∧ A 在 B 上）。
已完成（341 列）的輪跳過；未完成的輪用 --resume 接續。
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phys_repro_run as R  # noqa: E402

R.OUT = HERE / "phys_rep5_logs"
LAUNCH = R.REPO / "llm_label/ros2/grasp_webots_launch.py"
SRC, N_ROUNDS, N_TASKS = "recheck_qwen_round_official_full358.json", 5, 341


def launch(tag):
    import time
    log = R.OUT / f"{tag}_launch.log"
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
    R.OUT.mkdir(exist_ok=True)
    if subprocess.run(["pgrep", "-x", "webots-bin"], capture_output=True).returncode == 0:
        raise RuntimeError("已有 webots-bin 在跑，先關掉")
    for k in range(N_ROUNDS):
        out = HERE / f"plan_exec_phys_round_official_sync_r{k}.json"
        n = len(json.loads(out.read_text())["rows"]) if out.exists() else 0
        if n < N_TASKS:
            p = launch(f"r{k}")
            try:
                cmd = ["./plan_exec_phys_sync.py", "--fast", "--lift-check", "--traj-src", SRC, "--out", out.name] + (["--resume"] if out.exists() else [])
                with open(R.OUT / f"r{k}_stdout.log", "a") as lg:
                    r = subprocess.run(["bash", "-c", R.PRE + " ".join(cmd)], cwd=HERE, env=R.ENV, stdout=lg, stderr=subprocess.STDOUT)
                if r.returncode != 0:
                    raise RuntimeError(f"r{k} 失敗，見 {R.OUT / f'r{k}_stdout.log'}")
            finally:
                R.stop(p)
        n = len(json.loads(out.read_text())["rows"])
        if n != N_TASKS:
            raise RuntimeError(f"r{k} 只有 {n} 列")
        rep = subprocess.run(["/home/cho/.pyenv/versions/webots_visual_hull/bin/python3", "plan_exec_phys_report.py", out.name], cwd=HERE,
                             capture_output=True, text=True)
        if rep.returncode != 0:
            raise RuntimeError(f"r{k} report 失敗：{rep.stderr[-500:]}")
        print(f"r{k}", rep.stdout.strip().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
