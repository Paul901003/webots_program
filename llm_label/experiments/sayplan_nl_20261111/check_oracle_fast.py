#!/home/cho/.pyenv/versions/llava/bin/python3
"""check_oracle_fast.py — 規格 B 驗證 4、5：加速版 oracle 端對端比對（使用者 2026-11-11「開始」）。
資料：data/eval/llm_label_tasks_t2_stkb_strat_k10/tasks.json 全部 341 筆參考解檢查（190 可行＋151 不可行；篩題 oracle＝grasp_oracle_g17h_lazy_mm2_sgw，
  檢查器 plan_check_g17h_lazy，起始 HOME；t_ref 合計 4444 s）。
做法：同 t2_feasible_strat.py 的檢查流程（plan_check_g17h_lazy.check/load、每題新 Oracle 快取），只把 oracle 換成 exec/grasp_oracle_g17h_lazy_mm2_sgw_fast.py。
比對（逐筆）：feasible、fail_kind、fail_step、n_high、feedback 字串；逐步 oracle 結果（cmd/target/graspable 或 ok/gate，及夾取 axis/theta/h_sign/sign、
  放置 slot）與紀錄的 oracle_steps。任何不同逐筆列出（不 raise，全部跑完再報）。另記新舊耗時。
輸出：同資料夾 check_oracle_fast.json；stdout 摘要。需 move_group（ROS_DOMAIN_ID=59）。
"""
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17h_lazy as PC          # noqa: E402
import plan_llava as PL                    # noqa: E402
import t2_feasible_g17h_lazy as FL         # noqa: E402  (steps_log，同 t2_feasible_strat)

SRC = REPO / "data" / "eval" / "llm_label_tasks_t2_stkb_strat_k10" / "tasks.json"
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"
ORACLE = REPO / "llm_label" / "exec" / "grasp_oracle_g17h_lazy_mm2_sgw_fast.py"
KEYS = ("feasible", "fail_kind", "fail_step", "n_high", "feedback")
SK = ("cmd", "target", "graspable", "ok", "gate", "axis", "theta", "h_sign", "sign", "slot")

T = json.loads(SRC.read_text())
if not T["build_meta"]["oracle"].startswith("llm_label/exec/grasp_oracle_g17h_lazy_mm2_sgw.py"):
    raise RuntimeError(f"篩題 oracle 非預期：{T['build_meta']['oracle']}")
proc = PC.OracleProc(ORACLE); out = []; sgs = {}; t_new = 0.0
try:
    home = proc.ask(cmd="home")["q"]
    for k, t in enumerate(T["records"]):
        sc = t["scene"]
        if sc not in sgs:
            sgs[sc] = PC.load(SG_ROOT / sc / "scene_graph.json", home)
        sg, s0 = sgs[sc]
        T0 = time.perf_counter()
        o = PC.Oracle(proc, sc, len(sg["nodes"]))
        ck = PC.check(t["ref_plan"], sg, s0, (t["a"], t["b"]), o)
        dt = time.perf_counter() - T0; t_new += dt
        diff = {kk: (t["ref_check"].get(kk), ck.get(kk)) for kk in KEYS if t["ref_check"].get(kk) != ck.get(kk)}
        old_steps = [{kk: s.get(kk) for kk in SK} for s in t["oracle_steps"]]
        new_steps = [{kk: s.get(kk) for kk in SK} for s in FL.steps_log(o.log)]       # 同篩題時的 steps_log 格式
        step_diff = old_steps != new_steps
        out.append(dict(i=k, scene=sc, a=t["a"], b=t["b"], diff=diff, step_diff=step_diff, old_steps=old_steps if step_diff else None,
                        new_steps=new_steps if step_diff else None, t_old=t["t_ref"], t_new=dt))
        print(f"[{k + 1}/{len(T['records'])}] {sc} O{t['a']}→O{t['b']} 舊{t['ref_check']['feasible']} 新{ck['feasible']} "
              f"{'結果不同 ' + json.dumps(diff, ensure_ascii=False) if diff else ''}{' 步驟不同' if step_diff else ''} ({t['t_ref']:.1f}s→{dt:.1f}s)", flush=True)
finally:
    proc.close()
nd = sum(bool(r["diff"]) for r in out); ns = sum(r["step_diff"] for r in out)
print(f"驗證4：341 筆；檢查結果（{'/'.join(KEYS)}）不同 {nd} 筆；逐步 oracle 結果不同 {ns} 筆")
print(f"驗證5：耗時 舊 {sum(r['t_old'] for r in out):.0f}s → 新 {t_new:.0f}s")
(Path(__file__).with_suffix(".json")).write_text(json.dumps(out, indent=1, ensure_ascii=False))
