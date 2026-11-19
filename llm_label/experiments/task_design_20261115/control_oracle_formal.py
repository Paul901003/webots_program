#!/home/cho/.pyenv/versions/llava/bin/python3
"""control_oracle_formal.py — 對照：新 oracle（exec/grasp_oracle_formal.py）對 stkb 結果是否與 official 相同（TASK_SPEC.md §14，使用者 2026-11-16 確認）。
題目：sayplan_nl_20261111/recheck_qwen_round_official_full358.json 的 358 題，依 sha256(f"42|{scene}|{task_index}") 由小到大取前 --n 題。
流程與 recheck_qwen_round_official.py 相同（計畫＝該檔 final_plan、goals 取自 plans.json，場景圖 llm_label_sg_stkb_world），只換 oracle。
比較：每題 correct、fail_kind 與舊結果逐題比，印出相同／不同。不同的題要再用舊 oracle 重跑判斷是否為 RRT 隨機（另行確認後再做）。
輸出：本目錄 control_runs/<out>（已存在 raise）。
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label"))
sys.path.insert(0, str(HERE))
import plan_check_g17s_fast_round_official as PC  # noqa: E402
import screen_formal as SF                        # noqa: E402
import sp_names as SN                             # noqa: E402

OLD = REPO / "llm_label" / "experiments" / "sayplan_nl_20261111" / "recheck_qwen_round_official_full358.json"
PLAN_ROOT = REPO / "data" / "eval" / "llm_label_plan_sp_p1_qwen14b_v3_remote"
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=5); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    OUT = HERE / "control_runs" / a.out
    if OUT.exists():
        raise FileExistsError(OUT)
    old = json.loads(OLD.read_text())
    if old["build_meta"]["n"] != 358 or not old["build_meta"]["complete"]:
        raise RuntimeError("舊結果不完整")
    sel = sorted(old["rows"], key=lambda r: hashlib.sha256(f"42|{r['scene']}|{r['task_index']}".encode()).hexdigest())[:a.n]
    pv = SF.check_mg()
    os.environ["ORACLE_PRELOAD"] = ",".join(sorted({r["scene"] for r in sel}))
    rows = []; complete = False; proc = PC.OracleProc(oracle_path=SF.ORACLE)
    try:
        home = proc.ask(cmd="home")["q"]
        for r in sel:
            sc, ti = r["scene"], r["task_index"]
            t = json.loads((PLAN_ROOT / sc / "plans.json").read_text())["tasks"][ti]
            if t["final_plan"] != r["final_plan"]:
                raise RuntimeError(f"{sc}#{ti}: plans.json final_plan 與舊結果不同")
            sg, s0 = PC.load(SG_ROOT / sc / "scene_graph.json", home)
            rs = proc.ask(cmd="reset"); hc = proc.ask(cmd="home_check", scene=sc)
            if not hc["valid"]:
                new = dict(correct=False, fail_kind="home_violates_margin")
            else:
                orc = PC.Oracle(proc, sc, len(SN.ids(sg)))
                goals = [tuple(g) for g in t.get("goals", [(t["a"], t["b"])])]
                ck = SN.sp_check(t["final_plan"], sg, s0, goals, orc, PC)
                new = dict(correct=ck["correct"], fail_kind=ck["check_o"]["fail_kind"])
            same = new["correct"] == r["correct"] and new["fail_kind"] == r["fail_kind"]
            rows.append(dict(scene=sc, task_index=ti, old=dict(correct=r["correct"], fail_kind=r["fail_kind"]), new=new, same=same))
            print(f"{sc}#{ti} 舊 {r['correct']}/{r['fail_kind']}  新 {new['correct']}/{new['fail_kind']}  {'相同' if same else '不同'}", flush=True)
        complete = True
    finally:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(dict(build_meta=dict(script="llm_label/experiments/task_design_20261115/control_oracle_formal.py",
                                                       old=str(OLD.relative_to(REPO)), oracle=str(SF.ORACLE.relative_to(REPO)), n=len(rows),
                                                       complete=complete, move_group_params=pv, ros_domain_id=os.environ.get("ROS_DOMAIN_ID"),
                                                       order='sha256(f"42|{scene}|{task_index}") 由小到大'), rows=rows), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
