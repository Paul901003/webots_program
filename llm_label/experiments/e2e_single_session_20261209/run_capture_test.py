#!/usr/bin/python3
"""run_capture_test.py — SPEC.md 檢查 a/b 的第一段試通：開 e2e_webots_launch → e2e_capture.py（1 場景）→ 關。★ 新檔。
啟動/就緒/關閉照 task_design_20261115/phys_llm_v5c2_rep.py（ROS_DOMAIN_ID=62、三個 controller「Configured and activated」）。"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label" / "experiments" / "sayplan_nl_20261111"))
import phys_repro_run as R   # noqa: E402

LAUNCH = REPO / "llm_label" / "ros2" / "e2e_webots_launch.py"


def main():
    scene, out = sys.argv[1], Path(sys.argv[2])
    if subprocess.run(["pgrep", "-x", "webots-bin"], capture_output=True).returncode == 0:
        raise RuntimeError("已有 webots-bin 在跑")
    out.mkdir(parents=True, exist_ok=True)
    log = out / "launch.log"
    if log.exists():
        raise FileExistsError(log)
    p = subprocess.Popen(["bash", "-c", R.PRE + "exec ros2 launch " + str(LAUNCH)], env=R.ENV, stdout=open(log, "w"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    try:
        t0 = time.time()
        while True:
            s = log.read_text()
            if all(f"Configured and activated {c}" in s for c in ("joint_state_broadcaster", "arm_controller", "gripper_controller")):
                break
            if p.poll() is not None or time.time() - t0 > 180:
                raise RuntimeError(f"launch 未就緒，見 {log}")
            time.sleep(1)
        print(f"[run] launch 就緒 {time.time() - t0:.0f}s", flush=True)
        with open(out / "capture_stdout.log", "w") as lg:
            r = subprocess.run(["bash", "-c", R.PRE + f"exec /usr/bin/python3 {HERE / 'e2e_capture.py'} --scene {scene} --out {out}"],
                               env=R.ENV, stdout=lg, stderr=subprocess.STDOUT)
        print(f"[run] e2e_capture 結束碼 {r.returncode}", flush=True)
    finally:
        R.stop(p)
        print("[run] Webots 已關閉", flush=True)


if __name__ == "__main__":
    main()
