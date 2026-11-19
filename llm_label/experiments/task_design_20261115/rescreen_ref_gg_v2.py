#!/home/cho/.pyenv/versions/llava/bin/python3
"""rescreen_ref_gg_v2.py — 正式 540 題（k20_v2）的參考解，在「新開的 move_group」上全部重檢一次，與原篩題結果逐題對照（使用者 2026-11-19「照順序做」，項目 B）。★ 新檔。
起因：nb4_scene0421 參考解 11-16 篩題通過，11-19 新 move_group 上 10/10 失敗（recheck_runs/、replay_runs/）。本檔量影響範圍。
判定：與 screen_formal.py 第 94–111 行一字不差（同候選 ref_plan、sp_names.ids 轉名稱、reset → home_check → sp_names.sp_check、同 oracle）。
  題目取自 data/eval/llm_label_tasks_formal_k20_v2/tasks.json；場景圖照篩題（screen_formal.SG_ROOT，舊場景圖；節點與 on 與 v2 相同，規劃時已逐場斷言）。
原結果：tasks.json 每題的 screen.correct（全部 True，否則 raise）。
必須經 run_with_move_group.sh 執行（新開 move_group、跑完關掉）；本檔再斷言參數。
輸出：rescreen_runs/rescreen540.json（已存在 raise；中斷時 finally 寫已完成部分並標 complete=False）。
"""
import datetime
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(REPO / "llm_label" / "remote")); sys.path.insert(0, str(HERE))
import plan_check_g17s_fast_round_official as PC  # noqa: E402
import sp_names as SN                             # noqa: E402
import screen_formal as SCR                       # noqa: E402

TASKS = REPO / "data" / "eval" / "llm_label_tasks_formal_k20_v2" / "tasks.json"


def main():
    out = HERE / "rescreen_runs" / "rescreen540.json"
    if out.exists():
        raise FileExistsError(out)
    T = json.loads(TASKS.read_text()); tasks = T["tasks"]
    if len(tasks) != 540 or not all(t["screen"]["correct"] for t in tasks):
        raise RuntimeError("題數不是 540 或有原篩題未通過的題")
    pv = SCR.check_mg()
    os.environ["ORACLE_PRELOAD"] = ",".join(sorted({t["scene"] for t in tasks}))
    rows, complete, T0 = [], False, time.time()
    proc = PC.OracleProc(oracle_path=SCR.ORACLE)
    try:
        home = proc.ask(cmd="home")["q"]
        for n, t in enumerate(tasks):
            sc = t["scene"]
            sg, s0 = PC.load(REPO / "data" / "eval" / SCR.SG_ROOT[t["group"]] / sc / "scene_graph.json", home)
            idl = SN.ids(sg)
            if [idl[t["a"]], idl[t["b"]]] != [t["id_a"], t["id_b"]]:
                raise RuntimeError(f"{sc}: ids 與題目不符")
            plan_n = [dict(st, **{k: (st[k] if st[k] == "table" else idl[int(st[k][1:])]) for k in ("target", "destination") if k in st})
                      for st in t["ref_plan"]]
            proc.ask(cmd="reset"); hc = proc.ask(cmd="home_check", scene=sc)
            base = dict(cell=t["cell"], rank=t["rank"], key=t["key"], scene=sc, type=t["type"], screen_run=t["screen"]["run"])
            if not hc["valid"]:
                rows.append(dict(base, correct=False, fail_kind="home_violates_margin", feedback=None, oracle_log=[], t=None))
            else:
                orc = PC.Oracle(proc, sc, len(idl)); t1 = time.time()
                ck = SN.sp_check(plan_n, sg, s0, [(t["a"], t["b"])], orc, PC)
                rows.append(dict(base, correct=ck["correct"], fail_kind=ck["check_o"]["fail_kind"], feedback=ck["feedback"],
                                 oracle_log=orc.log, t=round(time.time() - t1, 3)))
            r = rows[-1]
            print(f"[{n + 1}/540] {r['cell']}#{r['rank']} {sc} correct={r['correct']} fail={r['fail_kind']}", flush=True)
        complete = True
    finally:
        proc.close()
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(dict(rows=rows, build_meta=dict(
            script="llm_label/experiments/task_design_20261115/rescreen_ref_gg_v2.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
            tasks_file=str(TASKS.relative_to(REPO)), tasks_built=T["build_meta"]["built"], oracle=str(SCR.ORACLE.relative_to(REPO)),
            checker="llm_label/plan_check_g17s_fast_round_official.py（sp_names.sp_check，同 screen_formal.py）",
            move_group="新開（run_with_move_group.sh）", move_group_params=pv, ros_domain_id=os.environ.get("ROS_DOMAIN_ID"),
            n_preload=len(os.environ["ORACLE_PRELOAD"].split(",")), complete=complete, n_done=len(rows), t_total=round(time.time() - T0, 1))),
            indent=1, ensure_ascii=False))
        print("寫入", out, "complete=", complete)


if __name__ == "__main__":
    main()
