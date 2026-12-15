#!/usr/bin/python3
"""e2e_session_v2.py — SPEC_stage4_runtime_flow.md：單次開啟流程，照實際運作的時間軸執行。★ 新檔（2026-12-09；上一版 e2e_session.py 保留不動）。
時間軸：
  t0 同時啟動：Webots（c2）、move_group（run_with_move_group_range.sh＋wait_go.sh，規劃程式等旗標）、SAM／MVS／主計算三個常駐程序（各自載模型）
  Webots 就緒 → 擺場景（評估層）→ 拍照：每張存檔後立刻複製到 captures_fast 並送 SAM 常駐切遮罩（手臂同時移往下一視角）
  12 張遮罩完成 → （感知執行緒，手臂同時回原位）主計算 3a、3b → MVS 常駐 → 主計算 5–13 → 放旗標 → 規劃 → 執行 → 判定 → 全部關閉
模式：預設 c2（整段）；--from-captures <場景照片目錄> 為 c1（用既有照片，不開 Webots、不執行，只到規劃）。
每個事件記牆鐘時間（相對 t0）到 <run>/session_meta.json 的 timeline；常駐程序的載入秒數、每個指令秒數、GPU 用量一起記。
--strace：三個常駐程序與規劃程式全程記開檔；舊 data/{eval,captures*,labels} 只准讀白名單（上一版白名單＋共用手臂剪影），否則判失敗。
用法：run_session_v2.sh <場> <key 前 10 碼> <run 目錄> [--strace] [--from-captures DIR]"""
import argparse
import json
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2e_session as S1   # noqa: E402  (allow_list／bad_opens／常數，同上一版)

REPO, TD, LAUNCH, PYW, TAG, EVR = S1.REPO, S1.TD, S1.LAUNCH, S1.PYW, S1.TAG, S1.EVR
W = HERE / "workers"
OUT_ROOT = "llm_label_plan_formal_pp_bbox_e2e"
STRACE = ["strace", "-f", "-qq", "-e", "trace=open,openat,openat2", "-o"]


class Clock:
    def __init__(self):
        self.t0 = time.time(); self.ev = []; self.lock = threading.Lock()

    def mark(self, name, **kw):
        with self.lock:
            self.ev.append(dict(t=round(time.time() - self.t0, 3), ev=name, **kw))
        print(f"[v2 +{time.time() - self.t0:7.2f}s] {name} {kw if kw else ''}", flush=True)


class Worker:
    """常駐程序：一行一 JSON（workers/_proto.py）。"""
    def __init__(self, name, exe, env, logs, clk, strace):
        self.name, self.clk = name, clk
        cmd = ([*STRACE, str(logs / f"w_{name}.strace")] if strace else []) + [str(exe)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(logs / f"w_{name}.log", "w"),
                                  env=env, text=True, bufsize=1, start_new_session=True)
        self.q = queue.Queue(); self.n = 0
        threading.Thread(target=self._read, daemon=True).start()
        clk.mark(f"{name}_start")

    def _read(self):
        for line in self.p.stdout:
            self.q.put(json.loads(line))
        self.q.put(None)

    def get(self, timeout=900):
        r = self.q.get(timeout=timeout)
        if r is None:
            raise RuntimeError(f"{self.name} 常駐程序結束了（見 w_{self.name}.log）")
        return r

    def ready(self):
        r = self.get()
        if not r.get("ready"):
            raise RuntimeError(f"{self.name} 啟動失敗：{r.get('error')}")
        self.clk.mark(f"{self.name}_ready", load_sec=r["load_sec"], gpu=r["gpu"]); return r

    def send(self, **d):
        self.n += 1; d["id"] = self.n; self.p.stdin.write(json.dumps(d) + "\n"); self.p.stdin.flush(); return self.n

    def result(self, label):
        r = self.get()
        if not r["ok"]:
            raise RuntimeError(f"{self.name} {label} 失敗：\n{r['error']}")
        self.clk.mark(f"{self.name}:{label}", sec=r["sec"], gpu=r.get("gpu")); return r

    def call(self, label, **d):
        self.send(**d); return self.result(label)

    def close(self):
        try:
            if self.p.poll() is None:
                self.p.stdin.write('{"cmd":"quit"}\n'); self.p.stdin.flush(); self.p.wait(timeout=30)
        except Exception:
            os.killpg(self.p.pid, signal.SIGKILL); self.p.wait(timeout=10)


def gpu_snapshot():
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    t = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return dict(apps=[x.strip() for x in r.stdout.strip().splitlines()], used_total_mib=t.stdout.strip())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("key"); ap.add_argument("run")
    ap.add_argument("--strace", action="store_true"); ap.add_argument("--from-captures", default=None)
    a = ap.parse_args(); sc = a.scene; run = Path(a.run).resolve(); c1 = a.from_captures is not None
    if run.exists():
        raise FileExistsError(run)
    if S1.sh(["pgrep", "-x", "webots-bin"]) or S1.sh(["pgrep", "-x", "move_group"]):
        raise RuntimeError("已有 webots-bin 或 move_group 在跑（不沿用、不自動關）")
    if subprocess.run(["bash", "-c", "ss -ltn | grep -q '127.0.0.1:8765 '"]).returncode != 0:
        raise RuntimeError("Qwen 通道沒開（127.0.0.1:8765）")
    T = {t["key"]: t for t in json.loads((EVR / "llm_label_tasks_formal_k10_v5" / "tasks.json").read_text())["tasks"]}
    hit = [t for k, t in T.items() if k.startswith(a.key)]
    if len(hit) != 1 or hit[0]["scene"] != sc:
        raise ValueError(f"key {a.key} 對到 {len(hit)} 題或場景不符")
    task = hit[0]; g0 = sc.split("_")[0]
    logs = run / "logs"; logs.mkdir(parents=True)
    ev = run / "data" / "eval"; ev.mkdir(parents=True)
    capdir = run / "data" / "captures_fast" / f"multi_{g0}"
    M = dict(script="llm_label/experiments/e2e_single_session_20261209/e2e_session_v2.py", spec="SPEC_stage4_runtime_flow.md", mode="c1" if c1 else "c2",
             from_captures=a.from_captures, scene=sc, key=task["key"], instruction=task["instruction"], strace=a.strace,
             started=datetime.now().isoformat(timespec="seconds"))
    mp = run / "session_meta.json"
    clk = Clock()

    def save():
        M["timeline"] = clk.ev; mp.write_text(json.dumps(M, indent=1, ensure_ascii=False))

    allow = S1.allow_list(sc) + [__import__("re").compile(r"/home/cho/webots_program(?:_arm)?/data/eval/srp_arm_masks_shared_balanced_n12(/|$)")]
    base_env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}   # PYENV_VERSION=system 保留（run_with_move_group_range.sh 內 ros2 launch 要用系統 python，同上一版）
    ws, P, plan, flag = {}, None, None, run / "go.flag"
    try:
        # ── t0：同時啟動 ──
        if not c1:
            wlog = logs / "webots_launch.log"
            P = subprocess.Popen(["bash", "-c", "exec ros2 launch " + str(LAUNCH)], env=dict(os.environ, ROS_DOMAIN_ID="62", PYENV_VERSION="system", WEBOTS_GUI="0"),
                                 stdout=open(wlog, "w"), stderr=subprocess.STDOUT, start_new_session=True)
            clk.mark("webots_start")
        pcmd = ["./run_with_move_group_range.sh", str(logs / "14_plan"), str(HERE / "wait_go.sh"), str(flag)] + \
               ([*STRACE, str(logs / "14_plan.strace")] if a.strace else []) + [str(HERE / "wrap/w_plan_pp.py"), "--out-root", OUT_ROOT, "--keys", a.key]
        plan = subprocess.Popen(pcmd, cwd=TD, env=dict(base_env, E2E_RUN=str(run), PP_BBOX_TAG=TAG, LLM_RRTC_RANGE="0.2"),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        clk.mark("move_group_launcher_start")
        plan_lines = []

        def plan_reader():
            with open(logs / "14_plan.log", "w") as lg:
                for line in plan.stdout:
                    t = round(time.time() - clk.t0, 3); lg.write(f"[+{t:8.3f}] {line}"); lg.flush(); plan_lines.append((t, line.rstrip()))
                    if "move_group 已就緒" in line or "wait_go：開始" in line or "[w_oracle_pp]" in line or "範例檢查通過" in line or " r1 tok=" in line:
                        clk.mark("plan_log", line=line.strip()[:120])
        threading.Thread(target=plan_reader, daemon=True).start()
        wenv = dict(base_env, E2E_RUN=str(run), E2E_SCENE=sc)
        for n in ("sam", "mvs", "main"):
            ws[n] = Worker(n, W / f"{n}_worker.py", wenv, logs, clk, a.strace)
        for n in ("sam", "mvs", "main"):
            ws[n].ready()
        M["gpu_after_ready"] = gpu_snapshot(); save()

        # ── 拍照（每張送 SAM）──
        samd = ev / "mobilesamv2_fast" / sc
        sent = []

        def send_sam(png):
            ws["sam"].send(cmd="seg", img=str(png), out=str(samd / png.stem)); sent.append(png.stem); clk.mark("sam_sent", view=png.stem)

        # 感知執行緒：12 張遮罩一到齊就開始 3–13，做完放規劃旗標（同時主執行緒的手臂還在回原位，SPEC 三、時間軸）
        perc = dict(err=None)

        def perception():
            try:
                M["sam"] = [ws["sam"].result("seg") for _ in range(12)]
                clk.mark("sam_all_done")
                R = {}
                for nm in ("3a_hull", "3b_surface"):
                    R[nm] = ws["main"].call(nm, cmd="step", name=nm)
                R["4_mvs"] = ws["mvs"].call("4_mvs", cmd="mvs", run=str(run), scene=sc)
                for nm in ("5_mvs_surface", "6_sem_cluster", "7_graph", "8_score", "9_merge_bbox", "10_scene_graph", "11_export_inst_masks", "12_pp_bbox_build", "13_clipnames"):
                    R[nm] = ws["main"].call(nm, cmd="step", name=nm)
                M["steps"] = {k: dict(sec=v["sec"], gpu=v.get("gpu")) for k, v in R.items()}
                M["gpu_after_perception"] = gpu_snapshot()
                M["main_modules"] = ws["main"].call("modules", cmd="modules")["modules"]
                flag.write_text("GO"); clk.mark("plan_go")
            except BaseException as e:
                perc["err"] = e
        pth = threading.Thread(target=perception, daemon=True); pth.start()
        if c1:
            capdir.mkdir(parents=True); shutil.copytree(a.from_captures, capdir / sc)
            clk.mark("c1_captures_copied")
            for png in sorted((capdir / sc).glob("view_*.png")):
                send_sam(png)
        else:
            os.environ["ROS_DOMAIN_ID"] = "62"
            import rclpy
            import e2e_capture as EC
            wlog = logs / "webots_launch.log"; tw = time.time()
            while not all(f"Configured and activated {c}" in wlog.read_text() for c in ("joint_state_broadcaster", "arm_controller", "gripper_controller")):
                if P.poll() is not None or time.time() - tw > 180:
                    raise RuntimeError(f"Webots 未就緒，見 {wlog}")
                time.sleep(0.5)
            clk.mark("webots_ready")
            rclpy.init(); hw = EC.Hw(); sup = EC.Sup()
            for ac in (hw.arm, hw.grip):
                if not ac.wait_for_server(timeout_sec=60):
                    raise RuntimeError("找不到 follow_joint_trajectory action")
            while hw.js is None:
                rclpy.spin_once(hw, timeout_sec=0.1)
            poses = lambda: {o["name"]: o["pos"] for o in sup.cmd(cmd="scene_poses")["objects"]}
            EC.go_home(hw); EC.spawn_scene(sup, sc); sup.cmd(cmd="wait", sec=1.5); M["poses_after_spawn"] = poses()
            clk.mark("scene_spawned")
            raw = run / "captures" / f"multi_{g0}" / sc
            (capdir / sc).mkdir(parents=True)
            stop = threading.Event()

            def watch():   # 位姿檔在 png 之後寫 → 看到位姿檔就代表該張 png 已存好；複製到 captures_fast 後送 SAM（原拍照目錄保留）
                seen = set()
                while not stop.is_set() or len(seen) < len(list(raw.glob("view_*_pose.json"))):
                    for pj in sorted(raw.glob("view_*_pose.json")) if raw.is_dir() else []:
                        v = pj.name[:-len("_pose.json")]
                        if v not in seen:
                            seen.add(v); clk.mark("captured", view=v)
                            shutil.copy2(raw / f"{v}.png", capdir / sc / f"{v}.png"); shutil.copy2(pj, capdir / sc / pj.name)
                            send_sam(capdir / sc / f"{v}.png")
                    time.sleep(0.05)
            th = threading.Thread(target=watch); th.start()
            try:
                EC.capture(hw, sup, sc, run)
            finally:
                stop.set(); th.join()
            EC.go_home(hw); M["poses_after_capture"] = poses()
            clk.mark("capture_done")
            M["obj_move_mm_capture"] = {n: round(1000 * math.dist(M["poses_after_spawn"][n], p), 3) for n, p in M["poses_after_capture"].items()}
            sup.f.close(); sup.s.close()
        if len(sent) != 12:
            raise RuntimeError(f"送 SAM {len(sent)} 張，不是 12")
        while pth.is_alive():
            pth.join(timeout=1)
        if perc["err"] is not None:
            raise perc["err"]
        save()

        # ── 規劃（move_group 已開）──
        rc = plan.wait(timeout=1200); clk.mark("plan_done", rc=rc)
        if rc != 0 or S1.sh(["pgrep", "-x", "move_group"]):
            raise RuntimeError(f"規劃 rc={rc} 或 move_group 殘留，見 logs/14_plan.log")
        if a.strace:
            M["forbidden_opens"] = {f.name: S1.bad_opens(f, allow) for f in sorted(logs.glob("*.strace"))}
            if any(M["forbidden_opens"].values()):
                raise RuntimeError(f"有禁讀：{M['forbidden_opens']}")
        rp = ev / OUT_ROOT / sc / f"{task['key'][:16]}.json"
        rec = json.loads(rp.read_text())["task"]
        M["plan"] = dict(stage=rec["stage"], n_rounds=rec["n_rounds"], executable=rec["executable"], correct=rec["correct"], final_plan=rec["final_plan"],
                         t_total=round(rec["t_total"], 2), rounds_t=[dict(t_gen=round(r["t_gen"], 2), t_check=round(r["t_check"], 2)) for r in rec["rounds"]])
        save()
        if c1:
            M["result"] = dict(note="c1：只到規劃")
        else:
            import e2e_execute as EX
            g = task["group"]; n_ = g0[len(g):]
            ann = json.loads((REPO / "data" / "labels" / g / n_ / sc / "actual" / "annotations.json").read_text())["images"][0]["objects"]   # 評估層
            sg_root = {"nb": "llm_label_sg_formal_world", "occb": "llm_label_sg_formal_world", "stkb": "llm_label_sg_stkb_world"}[g]
            names = [x["name"] for x in json.loads((EVR / sg_root / sc / "scene_graph.json").read_text())["nodes"]]   # 評估層
            exec_dir = run / "exec"; exec_dir.mkdir()
            if rec["correct"] or (rec["stage"] == "planned_goal_unresolved" and rec["rounds"][-1]["executable"]):
                hw.destroy_node(); clk.mark("exec_start")
                nd, ssup, _ = EX.setup(); nd.wait(0.3)
                q = [math.degrees(dict(zip(nd.js.name, nd.js.position))[j]) for j in EC.J]
                if max(abs(x - y) for x, y in zip(q, EC.HOME)) > 0.5:
                    raise RuntimeError(f"執行前手臂不在 HOME：{q}")
                row = EX.run(nd, ssup, task, rec, names, ann, q, str(rp.relative_to(REPO)))
                (exec_dir / "phys.json").write_text(json.dumps(dict(build_meta=EX.meta(), rows=[row]), ensure_ascii=False))
                M["poses_before_exec"] = {k: v["pos"] for k, v in row["init"].items()}
                clk.mark("exec_done", completed=row["completed"], stop=row["stop"])
                r = subprocess.run([PYW, str(TD / "phys_llm_v5c_report.py"), str(exec_dir / "phys.json")], capture_output=True, text=True)
                (logs / "16_report.log").write_text(r.stdout + r.stderr)
                if r.returncode != 0:
                    raise RuntimeError("判定失敗，見 logs/16_report.log")
                M["result"] = json.loads((exec_dir / "phys_report.json").read_text())["rows"][0]; clk.mark("report_done", success=M["result"]["success"])
            else:
                M["result"] = dict(success=False, reason="規劃未通過（不送執行，同正式物理）")
            rclpy.shutdown()
    finally:
        if plan is not None and plan.poll() is None:
            if not flag.exists():
                flag.write_text("ABORT")
            try:
                plan.wait(timeout=60)
            except Exception:
                os.killpg(plan.pid, signal.SIGINT); plan.wait(timeout=30)
        for w in ws.values():
            w.close()
        if P is not None:
            try:
                os.killpg(P.pid, signal.SIGINT); P.wait(timeout=30)
            except Exception:
                os.killpg(P.pid, signal.SIGKILL); P.wait(timeout=10)
            tw = time.time()
            while time.time() - tw < 40 and S1.sh(["pgrep", "-x", "webots-bin"]):
                time.sleep(1)
        M["webots_left"] = S1.sh(["pgrep", "-x", "webots-bin"]); M["move_group_left"] = S1.sh(["pgrep", "-x", "move_group"])
        clk.mark("closed", webots_left=M["webots_left"], move_group_left=M["move_group_left"])
        M["finished"] = datetime.now().isoformat(timespec="seconds"); save()
    print(f"[v2] 完成 結果={M.get('result')}", flush=True)


if __name__ == "__main__":
    main()
