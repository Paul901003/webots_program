#!/usr/bin/python3
"""e2e_session_r8b.py — SPEC_R8b_overlap_timeline.md §2.2。★ 新檔（2026-12-16）。＝e2e_session_r8.py，差別（照片邊拍邊進）：
  - 不檢查 t0 時 Qwen 通道；放旗標（GO）前等 --llm-ready 檔（run_r8b 看到通道 READY 才建立）且 8765 在聽。
  - --inp 由 real_r6_to_pipeline_v5 邊拍邊寫：t0 先等 r6_input_pre.json（底座、12 視角名）＋real_K.json；常駐就緒後，每張 stream/<view>.done 出現就複製該張照片／位姿進 run、送 SAM；
    12 張到齊後讀最終 r6_input_meta.json（須 v5、底座與 pre 相同）、才寫題目輸入（real_r8_task_inputs 需 12 個視角名）。
  - 主計算常駐改 workers/main_worker_real_v2.py（init 不複製剪影）；每張到時同時複製該張手臂剪影（srp_arm_masks）。
  - 規劃程序在 t0 就要 --keys：key 由 real_r8_task_inputs.build 的 (指令, a, b) 照同公式先算，寫題目後斷言相同。
原說明（r8）：e2e_session_r8.py — R8（SPEC_R8_task_menu_viz.md §3.3）。★ 新檔（2026-12-15）。＝e2e_session_r7_v4.py，差別：--instruction 換成 --task-spec <spec.json>（real_r8_task_inputs 的規格），題目輸入呼叫 real_r8_task_inputs.py、規劃 wrap 換 w_plan_pp_r8.py。
原說明（r7_v4）：e2e_session_r7_v4.py — ＝e2e_session_r7_v3.py，唯一差別：move_group 改用 run_with_move_group_range_bracket_v2.sh（就緒後斷言模型含支架，SPEC_R7 §17.8）。★ 新檔（2026-12-15）。
原說明（v3）：e2e_session_r7_v3.py — ＝e2e_session_r7_v2.py，唯一差別：規劃的 move_group 改由 run_with_move_group_range_bracket.sh 啟動（實機相機＋支架包絡模型，SPEC_R7 §17.5）。★ 新檔（2026-12-15）。
原說明（v2）：e2e_session_r7_v2.py — ＝e2e_session_r7.py，唯一差別：規劃改用 wrap/w_plan_pp_r7.py（其場景圖來源斷言接受 real_r7_task_inputs；舊 w_plan_pp_real 只接受 r6b → 3090 乾跑第 3 次 RuntimeError）（SPEC_R7 §16.9）。★ 新檔（2026-12-15）。
原說明（e2e_session_r7.py）：e2e_session_r7.py — R7：一句指令的實機 session（SPEC_R7_one_command.md §16）。
＝e2e_session_real.py，唯一差別：題目輸入改呼叫 real_robot/real_r7_task_inputs.py（名稱與指令由 --instruction 帶入），session_meta 的 script／spec 換成本檔。
用法（容器內）：/usr/bin/python3 e2e_session_r7.py <場> <inp run> <run 目錄> --instruction "Put the <A> on the <B>." [--strace]
原說明如下。
＝ e2e_session_v2 的 c1 時間軸（用已拍好的照片）：
  t0 同時啟動：move_group（run_with_move_group_range.sh＋wait_go.sh，規劃程式等旗標）、SAM／MVS／主計算三個常駐程序
  → 12 張照片逐張送 SAM → 感知執行緒 3a…13 → 放旗標 → 規劃 → 全部關閉。Webots 演示另由 webots_demo_real.py 執行（規劃完成後）。
與 v2 c1 的差別（實機）：
  - 照片／位姿／夾爪遮罩／real_K.json 來自 real_robot/real_r6_to_pipeline_v4.py 的輸出（--inp）；照片在 t0 前先複製進 run（題目輸入要列視角名）。
  - 題目輸入：real_robot/real_r6b_task_inputs.py（使用者告知的物體名稱＋1 題指令），t0 前寫進 run。
  - 常駐：sam_worker.py（不變）、mvs_worker_real.py、main_worker_real.py（實機 K、夾爪遮罩、步驟 12／13 實機 wrap）；每步 intrinsics 呼叫次數記錄，3a、4、5、6、7 須 > 0。
  - 規劃：wrap/w_plan_pp_real.py（題目檔 1 題；oracle＝w_oracle_pp_real.py，底座換 REAL_BASE_WORLD）。
  - 沒有執行／判定（實機無 GT）；--strace 白名單＝v2 的＋本 run。
用法：run_session_real.sh <場> <inp run> <run 目錄> [--strace]"""

import argparse
import json
import os
import re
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
import e2e_session as S1          # noqa: E402
import e2e_session_v2 as V2       # noqa: E402
sys.path.insert(0, str(HERE.parents[1] / "real_robot"))
import real_r8_task_inputs as TI  # noqa: E402
import hashlib                    # noqa: E402

TD, PYW = S1.TD, S1.PYW
W = HERE / "workers"
REAL = HERE.parents[1] / "real_robot"
OUT_ROOT = "llm_label_plan_formal_pp_bbox_e2e"
NEED_K = ("3a_hull", "5_mvs_surface", "6_sem_cluster", "7_graph")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("inp"); ap.add_argument("run"); ap.add_argument("--strace", action="store_true"); ap.add_argument("--task-spec", required=True)
    ap.add_argument("--llm-ready", required=True); ap.add_argument("--wait-timeout", type=float, default=300.0)
    a = ap.parse_args(); sc = a.scene; inp = Path(a.inp).resolve(); run = Path(a.run).resolve(); g0 = sc.split("_")[0]
    if run.exists():
        raise FileExistsError(run)
    if S1.sh(["pgrep", "-x", "webots-bin"]) or S1.sh(["pgrep", "-x", "move_group"]):
        raise RuntimeError("已有 webots-bin 或 move_group 在跑（不沿用、不自動關）")
    def wait_file(p, what, timeout):
        t = time.time()
        while not p.exists():
            if time.time() - t > timeout:
                raise TimeoutError(f"等 {what}（{p}）超過 {timeout:.0f} s")
            time.sleep(0.2)
    wait_file(inp / "r6_input_pre.json", "轉換程式開始", 120); time.sleep(0.2)
    meta_in = json.loads((inp / "r6_input_pre.json").read_text())
    if meta_in["script"] != "llm_label/real_robot/real_r6_to_pipeline_v5.py" or meta_in["scene"] != sc or len(meta_in["views"]) != 12:
        raise RuntimeError(f"--inp 不是 v5 轉換的 {sc}")
    src_cap = inp / "data" / "captures_fast" / f"multi_{g0}" / sc; src_arm = inp / "data" / "eval" / "srp_arm_masks" / sc
    logs = run / "logs"; logs.mkdir(parents=True); ev = run / "data" / "eval"; ev.mkdir(parents=True)
    capdir = run / "data" / "captures_fast" / f"multi_{g0}" / sc
    M = dict(script="llm_label/experiments/e2e_single_session_20261209/e2e_session_r8b.py", spec="SPEC_R8b_overlap_timeline.md", scene=sc, inp=str(inp),
             base_world=meta_in["base_world"], strace=a.strace, started=datetime.now().isoformat(timespec="seconds"))
    mp = run / "session_meta.json"; clk = V2.Clock()

    def save():
        M["timeline"] = clk.ev; mp.write_text(json.dumps(M, indent=1, ensure_ascii=False))

    # ── t0 前：內參、規格進 run；照片與題目輸入在 12 張到齊後 ──
    capdir.mkdir(parents=True); shutil.copy2(inp / "real_K.json", run / "real_K.json")
    shutil.copy2(a.task_spec, run / "task_spec.json")
    spec = json.loads((run / "task_spec.json").read_text()); ins0, _n, a0, b0, _d = TI.build(spec)
    task = dict(key=hashlib.sha256(json.dumps([sc, ins0, a0, b0]).encode()).hexdigest(), instruction=ins0, type=spec["type"])   # 同 real_r8_task_inputs.write 的公式
    M.update(key=task["key"], instruction=task["instruction"], task_type=task["type"]); clk.mark("key_ready")
    allow = S1.allow_list(sc) + [re.compile(r"/home/cho/webots_program(?:_arm)?/data/eval/srp_arm_masks_shared_balanced_n12(/|$)")]
    base_env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    renv = dict(REAL_K_JSON=str(run / "real_K.json"), REAL_ARM_SRC=str(src_arm), REAL_BASE_WORLD=json.dumps(meta_in["base_world"]))
    ws, plan, flag = {}, None, run / "go.flag"
    try:
        pcmd = ["./run_with_move_group_range_bracket_v2.sh", str(logs / "14_plan"), str(HERE / "wait_go.sh"), str(flag)] + \
               ([*V2.STRACE, str(logs / "14_plan.strace")] if a.strace else []) + [str(HERE / "wrap/w_plan_pp_r8.py"), "--out-root", OUT_ROOT, "--keys", task["key"][:10]]
        plan = subprocess.Popen(pcmd, cwd=TD, env=dict(base_env, E2E_RUN=str(run), PP_BBOX_TAG=S1.TAG, LLM_RRTC_RANGE="0.2", **renv),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        clk.mark("move_group_launcher_start")

        def plan_reader():
            with open(logs / "14_plan.log", "w") as lg:
                for line in plan.stdout:
                    t = round(time.time() - clk.t0, 3); lg.write(f"[+{t:8.3f}] {line}"); lg.flush()
                    if any(x in line for x in ("move_group 已就緒", "wait_go：開始", "模型檢查：", "[w_oracle_pp", "[w_plan_pp_real]", "範例檢查通過", " r1 tok=")):
                        clk.mark("plan_log", line=line.strip()[:160])
        threading.Thread(target=plan_reader, daemon=True).start()
        wenv = dict(base_env, E2E_RUN=str(run), E2E_SCENE=sc, **renv)
        for n, f in (("sam", "sam_worker.py"), ("mvs", "mvs_worker_real.py"), ("main", "main_worker_real_v2.py")):
            ws[n] = V2.Worker(n, W / f, wenv, logs, clk, a.strace)
        for n in ("sam", "mvs", "main"):
            ws[n].ready()
        M["gpu_after_ready"] = V2.gpu_snapshot(); save()
        samd = ev / "mobilesamv2_fast" / sc
        sent, last = [], time.time()
        while len(sent) < 12:
            new = sorted(set(p.stem for p in (inp / "stream").glob("view_*.done")) - set(sent)) if (inp / "stream").is_dir() else []
            if not new:
                if time.time() - last > a.wait_timeout:
                    raise TimeoutError(f"{a.wait_timeout:.0f} s 沒有新照片（已 {len(sent)}／12）")
                time.sleep(0.2); continue
            for v in new:
                if v not in meta_in["views"]:
                    raise RuntimeError(f"照片 {v} 不在預期視角")
                shutil.copy2(src_cap / f"{v}.png", capdir / f"{v}.png"); shutil.copy2(src_cap / f"{v}_pose.json", capdir / f"{v}_pose.json")
                shutil.copy2(src_arm / f"{v}_arm.png", ev / "srp_arm_masks" / sc / f"{v}_arm.png")   # main_worker_real_v2 init 不複製，逐張補
                ws["sam"].send(cmd="seg", img=str(capdir / f"{v}.png"), out=str(samd / v)); sent.append(v); last = time.time(); clk.mark("sam_sent", view=v)
        wait_file(inp / "stream" / "ALL.done", "轉換程式結束", 60)
        mfin = json.loads((inp / "r6_input_meta.json").read_text())
        if mfin["script"] != meta_in["script"] or mfin["base_world"] != meta_in["base_world"] or sorted(x["view"] for x in mfin["views"]) != sorted(meta_in["views"]):
            raise RuntimeError("最終 r6_input_meta 與 pre 不一致")
        r = subprocess.run([str(REAL / "real_r8_task_inputs.py"), str(run), sc, str(run / "task_spec.json")], capture_output=True, text=True)
        (logs / "00_task_inputs.log").write_text(r.stdout + r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f"題目輸入失敗：{r.stderr[-500:]}")
        tk = json.loads((ev / "real_task" / "tasks.json").read_text())["tasks"][0]
        if tk["key"] != task["key"]:
            raise RuntimeError(f"題目 key 與先算的不同：{tk['key']} vs {task['key']}")
        task = tk; clk.mark("inputs_ready")
        M["sam"] = [ws["sam"].result("seg") for _ in range(12)]; clk.mark("sam_all_done")
        R = {}
        for nm in ("3a_hull", "3b_surface"):
            R[nm] = ws["main"].call(nm, cmd="step", name=nm)
        R["4_mvs"] = ws["mvs"].call("4_mvs", cmd="mvs", run=str(run), scene=sc)
        for nm in ("5_mvs_surface", "6_sem_cluster", "7_graph", "8_score", "9_merge_bbox", "10_scene_graph", "11_export_inst_masks", "12_pp_bbox_build", "13_clipnames"):
            R[nm] = ws["main"].call(nm, cmd="step", name=nm)
        M["steps"] = {k: dict(sec=v["sec"], gpu=v.get("gpu"), realk_calls=v.get("realk_calls")) for k, v in R.items()}
        bad = [k for k in (*NEED_K, "4_mvs") if not R[k].get("realk_calls")]
        if bad:
            raise RuntimeError(f"這些步驟沒用到實機 K：{bad}")
        M["gpu_after_perception"] = V2.gpu_snapshot(); save()
        wait_file(Path(a.llm_ready), "Qwen 通道 READY", 600)
        if subprocess.run(["bash", "-c", "ss -ltn | grep -q '127.0.0.1:8765 '"]).returncode != 0:
            raise RuntimeError("llm_ready 已建立但 127.0.0.1:8765 沒在聽")
        clk.mark("llm_ready_seen")
        flag.write_text("GO"); clk.mark("plan_go")
        rc = plan.wait(timeout=1200); clk.mark("plan_done", rc=rc)
        if rc != 0 or S1.sh(["pgrep", "-x", "move_group"]):
            raise RuntimeError(f"規劃 rc={rc} 或 move_group 殘留，見 logs/14_plan.log")
        rp = ev / OUT_ROOT / sc / f"{task['key'][:16]}.json"
        rec = json.loads(rp.read_text())["task"]
        M["plan"] = dict(stage=rec["stage"], n_rounds=rec["n_rounds"], executable=rec["executable"], correct=rec["correct"], final_plan=rec["final_plan"],
                         goal_pred=rec.get("goal_pred"), goal_status=rec.get("goal_status"), ids=rec.get("ids"),
                         t_total=round(rec["t_total"], 2), rounds_t=[dict(t_gen=round(x["t_gen"], 2), t_check=round(x["t_check"], 2)) for x in rec["rounds"]])
        if a.strace:
            allow.append(re.compile(re.escape(str(run)) + r"(/|$)"))
            M["forbidden_opens"] = {f.name: S1.bad_opens(f, allow) for f in sorted(logs.glob("*.strace"))}
        save()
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
        M["move_group_left"] = S1.sh(["pgrep", "-x", "move_group"])
        clk.mark("closed", move_group_left=M["move_group_left"])
        M["finished"] = datetime.now().isoformat(timespec="seconds"); save()
    print(f"[r8b] 完成 規劃={M.get('plan')}", flush=True)


if __name__ == "__main__":
    main()
