#!/usr/bin/env python3
"""e2e_session_r8d.py — R8d（SPEC_R8c_home_return.md §7.3）。★ 新檔（2026-12-16）。e2e_session_r8b.py／r8c 不改。
＝ e2e_session_r8b.py 原樣 exec，原始碼在記憶體內換下列各處（各斷言恰好一次）：
  1. 規劃不再經 wait_go.sh：wrap/w_plan_pp_r8d.py 在第 0 s 就啟動並預熱（tokenizer、oracle），自己等 GO_FLAG。
  2. 「等規劃程序結束」→「等 E2E_RUN/plan_main_done.json」（規劃程序之後常駐處理回家請求；提前結束＝失敗）。
  3. 規劃結果寫完後：寫 plan_ready.json（run 腳本以此往下走，不再等容器結束）→ 關感知常駐模型（釋放 GPU）→ 等 session_stop（清理時 run 腳本寫）。
  4. finally：寫 session_stop（常駐規劃程序見到即關 oracle 並結束 → move_group 由 run_with_move_group 關）。
  5. session_meta 的 script／spec、規劃 log 標記多收 [w_plan_pp_r8d]。
REAL_HOME_DEG 必須已在環境變數（run_session_r8d.sh 設）。"""
import json, os
from pathlib import Path
if len(json.loads(os.environ["REAL_HOME_DEG"])) != 6:
    raise SystemExit("REAL_HOME_DEG 需 6 個角度")
W = Path(__file__).resolve().parent / "e2e_session_r8b.py"
s = W.read_text()
REP = [
 (', str(HERE / "wait_go.sh"), str(flag)] + \\', '] + \\'),
 ('str(HERE / "wrap/w_plan_pp_r8.py")', 'str(HERE / "wrap/w_plan_pp_r8d.py")'),
 ('env=dict(base_env, E2E_RUN=str(run), PP_BBOX_TAG=S1.TAG, LLM_RRTC_RANGE="0.2", **renv)', 'env=dict(base_env, E2E_RUN=str(run), PP_BBOX_TAG=S1.TAG, LLM_RRTC_RANGE="0.2", GO_FLAG=str(flag), **renv)'),
 ('"[w_plan_pp_real]",', '"[w_plan_pp_real]", "[w_plan_pp_r8d]", "[w_plan_pp_r8c]",'),
 ('''        rc = plan.wait(timeout=1200); clk.mark("plan_done", rc=rc)
        if rc != 0 or S1.sh(["pgrep", "-x", "move_group"]):
            raise RuntimeError(f"規劃 rc={rc} 或 move_group 殘留，見 logs/14_plan.log")
''', '''        pd, t_ = run / "plan_main_done.json", time.time()
        while not pd.exists():
            if plan.poll() is not None:
                raise RuntimeError(f"規劃程序提前結束 rc={plan.returncode}，見 logs/14_plan.log")
            if time.time() - t_ > 1200:
                raise TimeoutError("規劃超過 1200 s")
            time.sleep(0.05)
        rc = json.loads(pd.read_text())["rc"]; clk.mark("plan_done", rc=rc)
        if rc != 0:
            raise RuntimeError(f"規劃 rc={rc}，見 logs/14_plan.log")
'''),
 ('''            M["forbidden_opens"] = {f.name: S1.bad_opens(f, allow) for f in sorted(logs.glob("*.strace"))}
        save()
    finally:
''', '''            M["forbidden_opens"] = {f.name: S1.bad_opens(f, allow) for f in sorted(logs.glob("*.strace"))}
        save()
        (run / "plan_ready.json").write_text(json.dumps(dict(plan=str(rp)))); clk.mark("plan_ready"); save()
        for w in ws.values():
            w.close()
        ws.clear(); clk.mark("workers_closed"); save()
        while not (run / "session_stop").exists():
            if plan.poll() is not None:
                raise RuntimeError(f"常駐規劃程序意外結束 rc={plan.returncode}")
            time.sleep(0.2)
        clk.mark("session_stop_seen")
    finally:
'''),
 ('''            if not flag.exists():
                flag.write_text("ABORT")
''', '''            if not flag.exists():
                flag.write_text("ABORT")
            (run / "session_stop").touch()
'''),
 ('M = dict(script="llm_label/experiments/e2e_single_session_20261209/e2e_session_r8b.py", spec="SPEC_R8b_overlap_timeline.md",',
  'M = dict(script="llm_label/experiments/e2e_single_session_20261209/e2e_session_r8d.py", spec="SPEC_R8c_home_return.md §7", real_home_deg=json.loads(os.environ["REAL_HOME_DEG"]),'),
]
for old, new in REP:
    if s.count(old) != 1:
        raise SystemExit(f"e2e_session_r8b.py 找不到恰好一處：{old[:80]!r}")
    s = s.replace(old, new)
exec(compile(s, str(W), "exec"), {"__name__": "__main__", "__file__": str(W)})
