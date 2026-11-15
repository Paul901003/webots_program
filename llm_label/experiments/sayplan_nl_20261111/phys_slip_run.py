#!/usr/bin/python3
"""phys_slip_run.py — stkb6_scene0245#0 不同步版、同步版各跑 1 次並逐步記錄（使用者 2026-11-15「好」）。⚠ 題目設計不夠嚴謹，暫時驗證。
同 phys_repro_run.py 的 C1／C3（每次重新啟動 launch、--fast --lift-check、軌跡 recheck_qwen_round_official_full358.json），
只把啟動檔換成 grasp_webots_rec_launch.py、執行包裝換成 phys_slip_trace.py。輸出 phys_slip_0245/<nosync|sync>{.json,_rec.json,_stdout.log,_launch.log}；已存在則 raise。
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phys_repro_run as R  # noqa: E402

R.OUT = HERE / "phys_slip_0245"
LAUNCH = R.REPO / "llm_label/ros2/grasp_webots_rec_launch.py"



def _launch(tag):
    import os, time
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


def run(tag, extra):
    out, rec = R.OUT / f"{tag}.json", R.OUT / f"{tag}_rec.json"
    if out.exists() or rec.exists():
        raise RuntimeError(f"{out} 已存在")
    cmd = ["./phys_slip_trace.py", "--fast", "--lift-check", "--traj-src", R.SRC, "--out", str(out.relative_to(HERE)),
           "--tasks", R.TASK, "--rec", str(rec)] + extra
    r = subprocess.run(["bash", "-c", R.PRE + " ".join(cmd)], cwd=HERE, env=R.ENV, capture_output=True, text=True)
    (R.OUT / f"{tag}_stdout.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"{tag} 失敗：{r.stderr[-800:]}")
    print(tag, [l for l in r.stdout.splitlines() if l.startswith("[")], flush=True)


def main():
    R.OUT.mkdir(exist_ok=True)
    if subprocess.run(["pgrep", "-x", "webots-bin"], capture_output=True).returncode == 0:
        raise RuntimeError("已有 webots-bin 在跑，先關掉")
    for tag, extra in (("nosync", ["--nosync"]), ("sync", [])):
        p = _launch(tag)
        try:
            run(tag, extra)
        finally:
            R.stop(p)


if __name__ == "__main__":
    main()
