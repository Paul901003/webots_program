#!/usr/bin/python3
"""e2e_session.py — SPEC_stage3_plan_exec.md §二：Webots 只開一次，拍照 → 感知 → 規劃 → 在同一場景執行 → 判定。★ 新檔（2026-12-09）。
前置：Qwen 通道已開（127.0.0.1:8765）；沒有殘留 webots-bin／move_group。須在 ROS2 Jazzy 已 source 的 shell 執行（run_session.sh 負責）。
流程（每步記牆鐘秒數到 <run>/session_meta.json）：
  0 開 Webots（llm_label/ros2/e2e_webots_launch.py，ROS_DOMAIN_ID 62）
  1 評估層擺場景（annotations＋collision_select，同正式物理）→ 等 1.5 s（模擬秒）
  2 拍 12 視角（e2e_capture.capture，A-4 路徑）→ 移到 <run>/data/captures_fast
  3 感知 1–10（e2e_perception.py）  4 第 11–13 步（wrap/）  5 第 14 步規劃（run_with_move_group_range.sh＋wrap/w_plan_pp.py，range 0.2）
  6 第 15 步執行（e2e_execute.run，同步步進）  7 第 16 步判定（phys_llm_v5c_report.py）  8 關 Webots
--strace：3–5 每步記開檔；舊 data/{eval,captures*,labels} 只准讀 ALLOW 白名單（題目輸入與 prompt 範例參考，見 SPEC），否則停止。
評估層讀的（擺場景 annotations、位姿、接觸、GT 場景圖名稱、report）不在 strace 範圍內，另列在 session_meta。
用法：run_session.sh <場> <key 前 10 碼> <run 目錄> [--strace]"""
import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TD = REPO / "llm_label" / "experiments" / "task_design_20261115"
LAUNCH = REPO / "llm_label" / "ros2" / "e2e_webots_launch.py"
PYW = "/home/cho/.pyenv/versions/webots_visual_hull/bin/python3"
TAG = "occmalisBCEmpdp005p9_drop50"
EVR = REPO / "data" / "eval"
FORBID = re.compile(r'"(/home/cho/webots_program(?:_arm)?/data/(?:eval|captures[^/"]*|labels)/[^"]*)"')


def allow_list(sc):
    a = [f"llm_label_tasks_formal_k10_v5/", "llm_label_tasks_formal_cand/candidates.json",
         f"llm_label_sg_formal_world/{sc}/", f"llm_label_sg_stkb_world/{sc}/", f"llm_label_sg_gt_v2/{sc}/",       # 題目輸入（指令名詞命名，同正式 P-P）
         "llm_label_plan_formal_gg_v5_sub9/", "llm_label_plan_stkb3_geo_ex2_plain_g2/", "llm_label_plan_stkb_g17_8b_pilot3/",  # prompt 範例文字的建構與對照
         "llm_label_sg_gt_v2/stkb3_scene0021/", "llm_label_sg_stkb_world/stkb3_scene0021/"]                       # 範例場景（prompt 範例）
    # 檔案以完整路徑比；資料夾（結尾 /）同時接受「資料夾本身」（glob 列目錄時會開它，2026-12-09 第一次整段執行實測）
    return [re.compile(r"/home/cho/webots_program(?:_arm)?/data/eval/" + (re.escape(x.rstrip("/")) + r"(/|$)" if x.endswith("/") else re.escape(x) + "$")) for x in a]


def bad_opens(path, allow):
    bad = set()
    for ln in open(path):
        if "ENOENT" in ln:
            continue
        m = FORBID.search(ln)
        if m and not any(p.match(m.group(1)) for p in allow) and not re.fullmatch(r"/home/cho/webots_program(?:_arm)?/data/eval/?", m.group(1)):
            bad.add(m.group(1))
    return sorted(bad)


def sh(cmd):
    return subprocess.run(cmd, capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("key"); ap.add_argument("run"); ap.add_argument("--strace", action="store_true")
    a = ap.parse_args(); sc = a.scene; run = Path(a.run).resolve()
    if run.exists():
        raise FileExistsError(run)
    if sh(["pgrep", "-x", "webots-bin"]) or sh(["pgrep", "-x", "move_group"]):
        raise RuntimeError("已有 webots-bin 或 move_group 在跑（不沿用、不自動關）")
    if subprocess.run(["bash", "-c", "ss -ltn | grep -q '127.0.0.1:8765 '"]).returncode != 0:
        raise RuntimeError("Qwen 通道沒開（127.0.0.1:8765）")
    T = {t["key"]: t for t in json.loads((EVR / "llm_label_tasks_formal_k10_v5" / "tasks.json").read_text())["tasks"]}
    hit = [t for k, t in T.items() if k.startswith(a.key)]
    if len(hit) != 1 or hit[0]["scene"] != sc:
        raise ValueError(f"key {a.key} 對到 {len(hit)} 題或場景不符")
    task = hit[0]
    logs = run / "logs"; logs.mkdir(parents=True)
    M = dict(script="llm_label/experiments/e2e_single_session_20261209/e2e_session.py", spec="SPEC_stage3_plan_exec.md", scene=sc, key=task["key"],
             instruction=task["instruction"], strace=a.strace, started=datetime.now().isoformat(timespec="seconds"), steps=[])
    mp = run / "session_meta.json"

    def save():
        mp.write_text(json.dumps(M, indent=1, ensure_ascii=False))

    def step(name, fn):
        t0 = time.time(); r = fn(); M["steps"].append(dict(step=name, sec=round(time.time() - t0, 2), **(r or {}))); save()
        print(f"[session] {name} {M['steps'][-1]['sec']}s {r or ''}", flush=True)
        return r

    allow = allow_list(sc)

    def sub(name, cmd, env=None, cwd=None, trace=True):
        st = logs / f"{name}.strace"
        if a.strace and trace:
            cmd = ["strace", "-f", "-qq", "-e", "trace=open,openat,openat2", "-o", str(st)] + cmd
        with open(logs / f"{name}.log", "w") as lg:
            r = subprocess.run(cmd, env=dict(os.environ, E2E_RUN=str(run), **(env or {})), cwd=cwd, stdout=lg, stderr=subprocess.STDOUT)
        out = dict(returncode=r.returncode)
        if a.strace and trace:
            out["forbidden_opens"] = bad_opens(st, allow)
        if r.returncode != 0 or out.get("forbidden_opens"):
            raise RuntimeError(f"{name} 失敗：{out}，見 {logs / (name + '.log')}")
        return out

    # 0 開 Webots
    wlog = logs / "webots_launch.log"
    P = subprocess.Popen(["bash", "-c", "exec ros2 launch " + str(LAUNCH)], env=dict(os.environ, ROS_DOMAIN_ID="62", PYENV_VERSION="system", WEBOTS_GUI="0"),
                         stdout=open(wlog, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    try:
        def w0():
            t0 = time.time()
            while True:
                s = wlog.read_text()
                if all(f"Configured and activated {c}" in s for c in ("joint_state_broadcaster", "arm_controller", "gripper_controller")):
                    return None
                if P.poll() is not None or time.time() - t0 > 180:
                    raise RuntimeError(f"Webots 未就緒，見 {wlog}")
                time.sleep(1)
        step("0_webots_launch", w0)
        os.environ["ROS_DOMAIN_ID"] = "62"
        import rclpy
        sys.path.insert(0, str(HERE))
        import e2e_capture as EC
        rclpy.init(); hw = EC.Hw(); sup = EC.Sup()
        for ac in (hw.arm, hw.grip):
            if not ac.wait_for_server(timeout_sec=60):
                raise RuntimeError("找不到 follow_joint_trajectory action")
        while hw.js is None:
            rclpy.spin_once(hw, timeout_sec=0.1)
        poses = lambda: {o["name"]: o["pos"] for o in sup.cmd(cmd="scene_poses")["objects"]}

        def s1():
            EC.go_home(hw); EC.spawn_scene(sup, sc); sup.cmd(cmd="wait", sec=1.5); M["poses_after_spawn"] = poses(); return None
        step("1_spawn_scene（評估層）", s1)

        def s2():
            EC.capture(hw, sup, sc, run); EC.go_home(hw); M["poses_after_capture"] = poses()
            g = sc.split("_")[0]; dst = run / "data" / "captures_fast" / f"multi_{g}"; dst.mkdir(parents=True)
            shutil.move(str(run / "captures" / f"multi_{g}" / sc), str(dst / sc))
            d = {n: round(1000 * math.dist(M["poses_after_spawn"][n], p), 3) for n, p in M["poses_after_capture"].items()}
            return dict(obj_move_mm=d)
        step("2_capture", s2)
        sup.f.close(); sup.s.close()   # 交出 supervisor 連線（執行時改同步連線）。makefile 也要關：只關 socket 時底層連線不會關，supervisor 不會接新連線（2026-12-09 第二次整段執行卡 60 s 逾時）

        step("3_perception", lambda: sub("3_perception", [str(HERE / "e2e_perception.py"), sc] + (["--strace"] if a.strace else []), trace=False))
        if a.strace:
            pm = json.loads((run / "perception_meta.json").read_text())
            if any(s.get("forbidden_opens") for s in pm["steps"]):
                raise RuntimeError("感知段有禁讀")
        step("4_11_export_inst_masks", lambda: sub("11_export_inst_masks", [str(HERE / "wrap/w_export_inst_masks.py"), sc]))
        step("4_12_pp_bbox_build", lambda: sub("12_pp_bbox_build", [str(HERE / "wrap/w_pp_bbox_build.py"), sc]))
        step("4_13_clipnames", lambda: sub("13_clipnames", [str(HERE / "wrap/w_clipnames_bbox.py"), sc]))
        out_root = "llm_label_plan_formal_pp_bbox_e2e"
        tr = ["strace", "-f", "-qq", "-e", "trace=open,openat,openat2", "-o", str(logs / "14_plan.strace")] if a.strace else []

        def s5():
            with open(logs / "14_plan.log", "w") as lg:
                r = subprocess.run(["./run_with_move_group_range.sh", str(logs / "14_plan")] + tr + [str(HERE / "wrap/w_plan_pp.py"), "--out-root", out_root, "--keys", a.key],
                                   cwd=TD, env=dict(os.environ, E2E_RUN=str(run), PP_BBOX_TAG=TAG, LLM_RRTC_RANGE="0.2"), stdout=lg, stderr=subprocess.STDOUT)
            o = dict(returncode=r.returncode)
            if a.strace:
                o["forbidden_opens"] = bad_opens(logs / "14_plan.strace", allow)
            if r.returncode != 0 or o.get("forbidden_opens") or sh(["pgrep", "-x", "move_group"]):
                raise RuntimeError(f"規劃失敗或 move_group 殘留：{o}")
            return o
        step("5_14_plan", s5)
        rp = run / "data" / "eval" / out_root / sc / f"{task['key'][:16]}.json"
        rec = json.loads(rp.read_text())["task"]
        M["plan"] = dict(stage=rec["stage"], n_rounds=rec["n_rounds"], executable=rec["executable"], correct=rec["correct"], final_plan=rec["final_plan"],
                         t_total=round(rec["t_total"], 2)); save()

        sys.path.insert(0, str(HERE))
        import e2e_execute as EX
        g = task["group"]; n_ = sc.split("_")[0][len(g):]
        ann = json.loads((REPO / "data" / "labels" / g / n_ / sc / "actual" / "annotations.json").read_text())["images"][0]["objects"]   # 評估層
        sg_root = {"nb": "llm_label_sg_formal_world", "occb": "llm_label_sg_formal_world", "stkb": "llm_label_sg_stkb_world"}[g]   # 同 phys_llm_v5c2_sync.SG_ROOT
        names = [x["name"] for x in json.loads((EVR / sg_root / sc / "scene_graph.json").read_text())["nodes"]]   # 評估層（A/B 名、抬起檢查）
        exec_dir = run / "exec"; exec_dir.mkdir()
        execable = rec["correct"] or (rec["stage"] == "planned_goal_unresolved" and rec["rounds"][-1]["executable"])
        if execable:
            def s6():
                hw.destroy_node()
                nd, ssup, _ = EX.setup()
                nd.wait(0.3)
                if nd.js is None:
                    raise RuntimeError("執行 node 收不到 joint_states")
                q = [math.degrees(dict(zip(nd.js.name, nd.js.position))[j]) for j in EC.J]
                if max(abs(x - y) for x, y in zip(q, EC.HOME)) > 0.5:
                    raise RuntimeError(f"執行前手臂不在 HOME：{q}")
                row = EX.run(nd, ssup, task, rec, names, ann, q, str(rp.relative_to(REPO)))
                (exec_dir / "phys.json").write_text(json.dumps(dict(build_meta=EX.meta(), rows=[row]), ensure_ascii=False))
                M["poses_before_exec"] = {k: v["pos"] for k, v in row["init"].items()}
                return dict(completed=row["completed"], stop=row["stop"], lifts=[(s.get("lifted_obj"), s.get("lift_dz")) for s in row["steps"] if "lift_dz" in s])
            step("6_15_execute", s6)
            step("7_16_report", lambda: sub("16_report", [PYW, str(TD / "phys_llm_v5c_report.py"), str(exec_dir / "phys.json")], trace=False))
            M["result"] = json.loads((exec_dir / "phys_report.json").read_text())["rows"][0]
        else:
            M["result"] = dict(success=False, reason="規劃未通過（不送執行，同正式物理）")
        rclpy.shutdown()
    finally:
        t0 = time.time()
        try:
            os.killpg(P.pid, signal.SIGINT); P.wait(timeout=30)
        except Exception:
            os.killpg(P.pid, signal.SIGKILL); P.wait(timeout=10)
        while time.time() - t0 < 40 and sh(["pgrep", "-x", "webots-bin"]):
            time.sleep(1)
        M["webots_closed"] = not sh(["pgrep", "-x", "webots-bin"]); M["move_group_left"] = sh(["pgrep", "-x", "move_group"])
        M["finished"] = datetime.now().isoformat(timespec="seconds"); save()
        print(f"[session] Webots 已關閉={M['webots_closed']} move_group 殘留={M['move_group_left']}", flush=True)
    print(f"[session] 成功={M['result'].get('success')}", flush=True)


if __name__ == "__main__":
    main()
