#!/usr/bin/env python3
"""real_moveit_home.py — 失敗後回拍照 HOME（SPEC_R8c_home_return.md §3；使用者 12-16「好」）。★ 新檔（2026-12-16）。real_safe_home_v4.py 不動。
前提：使用者已人工處理現場（開爪、取下物體、清開手臂周圍）。本程式不知道桌上物體，只檢查手臂自碰撞、相機支架與桌面（＋3 cm TABLE_PAD）。
步驟：
  1 夾爪須已啟動且張開（POS ≤ 5），否則 raise「請先開爪」（規劃以張爪模型檢查）。
  2 常開連線（real_r5_capture_v10.Stream）讀目前姿勢；目標＝--capture-plan metadata.home_deg，底座取最接近目前底座的 ±360k（其餘軸照原值）。
  3 容器（real_r7_p2_docker_v3.sh）內 r8/moveit_home_inner.sh：開 move_group（bracket_v2）→ real_moveit_home_plan.py 規劃 → 關 move_group → RViz 循環播放路徑。
  4 印摘要，等 Enter（Ctrl-C 取消、手臂不動）→ 關 RViz → 再讀姿勢（與規劃起點差 ≤ 0.5°，否則 raise）→ servoj（時間 ×--scale）。失敗 stopj。
輸出 runs/home/<名>/{req.json, plan.json, docker.log, run.json}。⚠ 含實驗室 IP 的模組由環境變數 UR_IP 帶入；只在本機 commit，不 push。
用法（3090 主機）：UR_IP=… python3 real_moveit_home.py [--scale 2]"""
import argparse, datetime, json, math, os, socket, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "experiments" / "e2e_single_session_20261209" / "real"))
import real_r5_capture_v6 as V6    # noqa: E402
import real_r5_capture_v10 as V10  # noqa: E402
from gripper_socket2 import Gripper  # noqa: E402
if "input" in vars(V6):
    del V6.input
U = V6.U
SEG_START_TOL_DEG = 0.5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--capture-plan", default=str(HERE / "runs" / "r5" / "planned_paths_real_f1214b.json")); a = ap.parse_args()
    if a.scale < 1:
        raise RuntimeError("--scale 不可 < 1")
    name = "home_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"); od = HERE / "runs" / "home" / name; od.mkdir(parents=True)
    HOME = [float(v) for v in json.loads(Path(a.capture_plan).read_text())["metadata"]["home_deg"]]
    log = dict(script="llm_label/real_robot/real_moveit_home.py", spec="SPEC_R8c_home_return.md §3", host=socket.gethostname(), scale=a.scale, home_deg=HOME,
               started=datetime.datetime.now().isoformat(timespec="seconds"), ok=False)
    save = lambda: (od / "run.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    g = Gripper(U.UR_IP)
    try:
        st = g.state(); log["gripper"] = st
        if st["STA"] != 3 or st["POS"] > 5:
            raise RuntimeError(f"夾爪未啟動或沒張開（STA={st['STA']}、POS={st['POS']}）：請先開爪（規劃用張爪模型）")
    finally:
        g.close_sock()
    S = V10.Stream(); U.read_q = S.read_q
    q0 = np.degrees(np.array(U.read_q()[0]))
    goal = list(HOME); ks = [k for k in range(-1, 2) if abs(HOME[0] + 360 * k) <= 360]
    goal[0] = HOME[0] + 360 * min(ks, key=lambda k: abs(q0[0] - HOME[0] - 360 * k))
    req = dict(q_deg=q0.round(6).tolist(), goal_deg=goal, read_at=datetime.datetime.now().isoformat(timespec="seconds"))
    (od / "req.json").write_text(json.dumps(req)); log["req"] = req; save()
    print(f"目前姿勢 {q0.round(2).tolist()}\n目標（拍照 HOME）{goal}\n規劃中（容器內開 move_group；約 30–60 s）…", flush=True)
    dn = "mhome_" + name
    P = subprocess.Popen(["bash", str(HERE / "r7/p2/real_r7_p2_docker_v3.sh"), "bash", str(HERE / "r8/moveit_home_inner.sh"), str(od)],
                         env=dict(os.environ, DOCKER_NAME=dn), stdin=subprocess.DEVNULL, stdout=open(od / "docker.log", "w"), stderr=subprocess.STDOUT)

    def close_docker():
        (od / "rviz_close").touch()
        try:
            P.wait(30)
        except subprocess.TimeoutExpired:
            subprocess.run(["sudo", "docker", "stop", dn], check=False)

    try:
        t0 = time.time()
        while not (od / "rviz_ready").exists():
            if P.poll() is not None:
                pl = json.loads((od / "plan.json").read_text()) if (od / "plan.json").exists() else None
                log["plan"] = pl; save()
                raise RuntimeError(f"容器結束（rc={P.returncode}），沒有回家路徑：" + (str({k: pl[k] for k in ('ok', 'error_code', 'precheck', 'contacts')}) if pl else f"見 {od / 'docker.log'}"))
            if time.time() - t0 > 300:
                raise RuntimeError("300 s 內 RViz 沒就緒")
            time.sleep(0.5)
        pl = json.loads((od / "plan.json").read_text()); log["plan"] = {k: v for k, v in pl.items() if k not in ("points", "times")}; save()
        pts = np.array(pl["points"], float); tms = np.array(pl["times"], float)
        print(f"回家路徑：{len(pts)} 點、規劃 {tms[-1]:.1f} s ×{a.scale}＝{tms[-1] * a.scale:.1f} s；各軸最大轉動 {np.abs(np.diff(pts, axis=0)).sum(0).round(1).tolist()}°\n"
              f"RViz 正在循環播放這條路徑。⚠ 本程式不知道桌上物體：請確認手臂周圍已清開。", flush=True)
        input(">>> 按 Enter 執行回家（Ctrl-C 取消、手臂不動）…")
        close_docker()
        qn = np.array(U.read_q()[0]); rp = np.radians(pts); d0 = float(np.degrees(np.abs(qn - rp[0])).max())
        if d0 > SEG_START_TOL_DEG:
            raise RuntimeError(f"目前姿勢與規劃起點差 {d0:.2f}° > {SEG_START_TOL_DEG}°（規劃後手臂被移動過？請重跑）")
        rp[0] = qn
        r = V6.run_segment_servo(rp, tms, "moveit_home", a.scale); log["exec"] = dict(r)
        log.update(ok=True, q_end_deg=np.degrees(np.array(U.read_q()[0])).round(4).tolist(), finished=datetime.datetime.now().isoformat(timespec="seconds")); save()
        print(f"已回拍照 HOME：{log['q_end_deg']}（{r['t_exec']} s、偏離最大 {r['max_dev_deg']}°）→ {od / 'run.json'}", flush=True)
    except BaseException as e:
        log.update(error=repr(e)); save()
        if "exec" not in log and P.poll() is None:
            close_docker()
        try:
            U.send_script("stopj(2.0)\n")
        except Exception:   # noqa: BLE001
            pass
        raise


if __name__ == "__main__":
    main()
