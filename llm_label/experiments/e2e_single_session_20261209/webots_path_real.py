#!/usr/bin/python3
"""webots_path_real.py — ★ 新檔（2026-12-14）：＝ webots_demo_real.py，但只播放規劃路徑、不模擬夾取（使用者：「直接生成路徑跑路徑就好嘛？不用真的夾東西 夾東西是實體的事情」）。
差別：物體 static（只有外形、無碰撞、無物理，純顯示）；不呼叫 e2e_execute.run，改為逐段播放最後一輪軌跡：手臂段 nd.arm_seg（同 TIME_SCALE），
夾爪段直接轉到規劃的 finger_to（閉合）或 0（張開），不偵測夾持、不做抬起檢查；記每段誤差與結束關節。物體不會跟著夾爪動（純路徑演示）。輸出 <run>/path_demo/。
原說明：webots_demo_real.py — 實機場景的規劃結果在 Webots（有畫面）演示（SPEC_R6b_session_real.md §4）。★ 新檔（2026-12-14）。
輸入：e2e_session_real 的 run（規劃紀錄、pp_shapes 網格、session_meta.base_world）。
流程：檢查沒有 webots-bin／move_group → 啟動 llm_label/ros2/e2e_webots_launch_real.py（世界 llm_label_e2e_ros2_real.wbt：UR5e 在實機底座位置）
  → 等控制器就緒 → 手臂回 HOME、夾爪開 → spawn_mesh_scene 擺 pp_shapes 的 node*.ply（轉 .obj、以頂點平均為 Solid 原點；質量每個 MASS_KG）
  → e2e_execute.run 執行規劃最後一輪軌跡（同 v2 的執行：同步步進、FAST、力矩、抬起檢查）→ 停 HOLD_S 秒讓使用者看畫面 → 關閉 Webots。
沒有 GT：不呼叫 phys_report；只寫 <run>/demo/demo.json（每步 seg 誤差、夾爪、抬起量、各物體前後位置）。
⚠ 物體＝hull 形狀、質量／摩擦為設定值，演示的物理結果不代表實機（SPEC §4）。
用法：run_demo_real.sh <run> [--hold 秒]"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2e_session as S1   # noqa: E402

REPO = S1.REPO
LAUNCH = REPO / "llm_label" / "ros2" / "e2e_webots_launch_real.py"
TAG = S1.TAG
PYW = S1.PYW
OUT_ROOT = "llm_label_plan_formal_pp_bbox_e2e"
MASS_KG = 0.1
COLORS = [(0.2, 0.2, 0.2), (0.95, 0.95, 0.95), (0.2, 0.85, 0.2), (0.9, 0.8, 0.5), (0.9, 0.8, 0.5), (0.9, 0.8, 0.5), (0.9, 0.8, 0.5)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--hold", type=float, default=20.0)
    a = ap.parse_args(); run = Path(a.run).resolve()
    SM = json.loads((run / "session_meta.json").read_text()); sc = SM["scene"]
    out = run / "path_demo"
    if out.exists():
        raise FileExistsError(out)
    if S1.sh(["pgrep", "-x", "webots-bin"]) or S1.sh(["pgrep", "-x", "move_group"]):
        raise RuntimeError("已有 webots-bin 或 move_group 在跑")
    wbt = (REPO / "worlds" / "llm_label_e2e_ros2_real.wbt").read_text()
    bw = SM["base_world"]
    import re
    tr = [float(v) for v in re.search(r"DEF UR5E UR5e \{\n  translation (\S+) (\S+) (\S+)", wbt).groups()]
    if max(abs(x - y) for x, y in zip(tr, bw)) > 5e-5:
        raise RuntimeError(f"世界檔手臂位置 {tr} ≠ session 的 base_world {bw}")
    ev = run / "data" / "eval"
    T = json.loads((ev / "real_task" / "tasks.json").read_text())["tasks"][0]
    rec = json.loads((ev / OUT_ROOT / sc / f"{T['key'][:16]}.json").read_text())["task"]
    shp = ev / f"llm_label_pp_shapes_bbox_{TAG}" / sc
    S = json.loads((shp / "shapes.json").read_text())
    out.mkdir(); objd = out / "objs"; objd.mkdir()
    names, objs = [], []
    conv = ("import json,sys,numpy as np,trimesh\nfrom pathlib import Path\nshp,objd=Path(sys.argv[1]),Path(sys.argv[2]);out={}\n"
            "for p in sorted(shp.glob('node*.ply')):\n m=trimesh.load(p,process=False);c=np.asarray(m.vertices).mean(0)\n"
            " trimesh.Trimesh(np.asarray(m.vertices)-c,np.asarray(m.faces),process=False).export(objd/(p.stem+'.obj'));out[p.stem]=c.tolist()\n"
            "print(json.dumps(out))")   # 系統 python 沒有 trimesh → 用 webots_visual_hull 轉 .obj（頂點減平均）
    r = subprocess.run([PYW, "-c", conv, str(shp), str(objd)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"網格轉換失敗：{r.stderr[-500:]}")
    cent = json.loads(r.stdout.strip().splitlines()[-1])
    for n in S["nodes"]:
        c = cent[f"node{n['id']:02d}"]; f = objd / f"node{n['id']:02d}.obj"
        nm = f"pp_node{n['id']:02d}"; names.append(nm)
        objs.append(dict(name=nm, obj=str(f), translation=c, static=True, mass=MASS_KG, color=list(COLORS[n["id"] % len(COLORS)])))
    ga, gb = rec["goal_pred"]
    t = dict(T, a=ga, b=gb, name_a=names[ga], name_b=names[gb])
    D = dict(script="llm_label/experiments/e2e_single_session_20261209/webots_path_real.py", spec="SPEC_R6b_session_real.md §4", run=str(run), scene=sc,
             started=datetime.now().isoformat(timespec="seconds"), world="worlds/llm_label_e2e_ros2_real.wbt", base_world=bw, mass_kg=MASS_KG,
             objects=objs, plan=rec["final_plan"], goal_pred=rec["goal_pred"], note="物體＝pp_shapes hull 網格，static 純顯示；只播放路徑，不模擬夾取")
    os.environ["ROS_DOMAIN_ID"] = "62"
    wlog = out / "webots_launch.log"
    P = subprocess.Popen(["bash", "-c", "exec ros2 launch " + str(LAUNCH)], env=dict(os.environ, ROS_DOMAIN_ID="62", PYENV_VERSION="system", WEBOTS_GUI="1"),
                         stdout=open(wlog, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    try:
        import rclpy
        import e2e_capture as EC
        import e2e_execute as EX
        tw = time.time()
        while not all(f"Configured and activated {c}" in wlog.read_text() for c in ("joint_state_broadcaster", "arm_controller", "gripper_controller")):
            if P.poll() is not None or time.time() - tw > 180:
                raise RuntimeError(f"Webots 未就緒，見 {wlog}")
            time.sleep(0.5)
        rclpy.init(); hw = EC.Hw(); sup = EC.Sup()
        for ac in (hw.arm, hw.grip):
            if not ac.wait_for_server(timeout_sec=60):
                raise RuntimeError("找不到 follow_joint_trajectory action")
        while hw.js is None:
            rclpy.spin_once(hw, timeout_sec=0.1)
        EC.go_home(hw)
        D["spawn"] = sup.cmd(cmd="spawn_mesh_scene", objects=objs)["objects"]; sup.cmd(cmd="wait", sec=1.5)
        D["poses_after_settle"] = sup.cmd(cmd="scene_poses")["objects"]
        sup.f.close(); sup.s.close(); hw.destroy_node()
        nd, ssup, _ = EX.setup(); nd.wait(0.3)
        ssup.cmd(cmd="mode", fast=False); D["mode"] = "REAL_TIME（EX.setup 設 FAST 會關掉畫面；演示改回即時，步進方式不變）"
        q = [math.degrees(dict(zip(nd.js.name, nd.js.position))[j]) for j in EC.J]
        if max(abs(x - y) for x, y in zip(q, EC.HOME)) > 0.5:
            raise RuntimeError(f"執行前手臂不在 HOME：{q}")
        last = rec["rounds"][-1]; co = last["check_o"]
        if not (rec["correct"] and co["feasible"] and co.get("trajectory")):
            raise RuntimeError("最後一輪不是可行且正確的軌跡")
        steps = []
        for s_ in co["trajectory"]:
            st = dict(step=s_["step"], action=s_["action"], seg=[])
            for gseg in s_["segments"]:
                if gseg["kind"] in ("rrt", "cartesian"):
                    st["seg"].append(dict(kind=gseg["kind"], err=nd.arm_seg(gseg, EX.PE.TIME_SCALE)))
                elif gseg["kind"] == "gripper":
                    f = float(gseg["finger_to"]); nd.run(nd.grip, EX.GP.G, [[f, f]], [1.0])
                    st["seg"].append(dict(kind="gripper", finger_to=f, fingers=nd.fingers()))
                else:
                    raise RuntimeError(f"未知段落 {gseg['kind']}")
            st["q_end_deg"] = [round(math.degrees(dict(zip(nd.js.name, nd.js.position))[j]), 3) for j in EC.J]; steps.append(st)
            print(f"[path] {s_['action']}：{len(st['seg'])} 段", flush=True)
        D["steps"] = steps; D["finished"] = datetime.now().isoformat(timespec="seconds")
        (out / "demo.json").write_text(json.dumps(D, indent=1, ensure_ascii=False))
        print(f"[path] 播完 {len(steps)} 步；畫面保留 {a.hold} s", flush=True)
        ssup.cmd(cmd="manual", on=False)
        time.sleep(a.hold)
        rclpy.shutdown()
    finally:
        if not (out / "demo.json").exists():
            (out / "demo_failed.json").write_text(json.dumps(D, indent=1, ensure_ascii=False, default=str))
        try:
            os.killpg(P.pid, signal.SIGINT); P.wait(timeout=30)
        except Exception:
            os.killpg(P.pid, signal.SIGKILL); P.wait(timeout=10)
        tw = time.time()
        while time.time() - tw < 40 and S1.sh(["pgrep", "-x", "webots-bin"]):
            time.sleep(1)
        print(f"[demo] Webots 殘留：{S1.sh(['pgrep', '-x', 'webots-bin'])}", flush=True)


if __name__ == "__main__":
    main()
