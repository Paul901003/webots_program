#!/home/cho/.pyenv/versions/llava/bin/python3
"""screen_formal.py — 正式出題 G-G 篩題（TASK_SPEC.md §6、§14，使用者 2026-11-16 確認）。
流程同 sayplan_nl_20261111/recheck_qwen_round_official.py：每題 reset → home_check（不符→ fail_kind="home_violates_margin"，不執行）
  → sp_names.sp_check。計畫＝候選的 ref_plan（O 編號轉成 sp_names.ids 名稱，走與 Qwen 計畫相同的判定路徑），goals＝[(a, b)]。
checker＝plan_check_g17s_fast_round_official；oracle＝llm_label/exec/grasp_oracle_formal.py（＝official，只多依前綴選場景圖根目錄）。
順序：每格依候選 key（sha256(f"42|scene|a|b")）由小到大。接續：讀本目錄 screen_runs/*.json 既有結果，每格已篩名次須為 0..m-1 連續
  （否則 raise），本次從第 m 名接著篩；同一題不重篩。停止：該格（既有＋本次）correct 數達 --k，或本次已篩 --max 題，或候選用完。
前置：ROS_DOMAIN_ID 指定的 move_group＝llm_label/moveit/planning_camfix_nodup_validate_lvsf_totg_launch.py，啟動前讀回參數斷言。
用法：screen_formal.py --cells nb|both_clear|N3,... --k 20 [--max 5] --out run01.json  （輸出 screen_runs/<out>，已存在 raise）
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17s_fast_round_official as PC  # noqa: E402
import sp_names as SN                             # noqa: E402

CAND = REPO / "data" / "eval" / "llm_label_tasks_formal_cand" / "candidates.json"
ORACLE = REPO / "llm_label" / "exec" / "grasp_oracle_formal.py"
RUNS = HERE / "screen_runs"
SG_ROOT = {"nb": "llm_label_sg_formal_world", "occb": "llm_label_sg_formal_world", "stkb": "llm_label_sg_stkb_world"}


def prev_rows():
    rows = []
    for f in sorted(RUNS.glob("*.json")):
        d = json.loads(f.read_text())
        if d["build_meta"]["candidates_built"] is None or not d["build_meta"]["complete"]:
            raise RuntimeError(f"{f}: 來源不明或未完成（中斷的 run 要先處理）")
        rows += [dict(r, _run=f.name, _cand_built=d["build_meta"]["candidates_built"]) for r in d["rows"]]
    return rows


def check_mg():
    pv = {}
    for name in ("ompl.ur5e_arm.longest_valid_segment_fraction", "ompl.totg.path_tolerance"):
        pv[name] = subprocess.run(["ros2", "param", "get", "/move_group", name], capture_output=True, text=True).stdout.strip()
    if "0.00036" not in pv["ompl.ur5e_arm.longest_valid_segment_fraction"] or "0.01" not in pv["ompl.totg.path_tolerance"]:
        raise RuntimeError(f"move_group 參數不符：{pv}")
    return pv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True); ap.add_argument("--k", type=int, default=20); ap.add_argument("--max", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    OUT = RUNS / a.out
    if OUT.exists():
        raise FileExistsError(OUT)
    C = json.loads(CAND.read_text())
    built = C["build_meta"]["built"]
    prev = prev_rows()
    if any(r["_cand_built"] != built for r in prev):
        raise RuntimeError("既有篩題結果來自不同版本的 candidates.json")
    plan = {}
    for cell in a.cells.split(","):
        cand = C["cells"][cell]
        done = sorted(r["rank"] for r in prev if r["cell"] == cell)
        if done != list(range(len(done))):
            raise RuntimeError(f"{cell}: 既有名次不連續 {done[:10]}…")
        if len({r['key'] for r in prev if r['cell'] == cell}) != len(done):
            raise RuntimeError(f"{cell}: 既有結果有重複題")
        for r in prev:
            if r["cell"] == cell and cand[r["rank"]]["key"] != r["key"]:
                raise RuntimeError(f"{cell}#{r['rank']}: key 與候選不符")
        plan[cell] = dict(start=len(done), n_correct_prev=sum(r["correct"] for r in prev if r["cell"] == cell))
    queue = []
    for cell, p in plan.items():
        cand = C["cells"][cell]
        need = a.k - p["n_correct_prev"]
        n_max = len(cand) - p["start"] if a.max is None else min(a.max, len(cand) - p["start"])
        queue.append((cell, p["start"], need, n_max))
    pv = check_mg()
    # 預載：本次可能篩到的場景（每格最多 n_max 題）
    pre = sorted({C["cells"][cell][i]["scene"] for cell, s, need, n in queue for i in range(s, s + n)})
    os.environ["ORACLE_PRELOAD"] = ",".join(pre)
    RUNS.mkdir(exist_ok=True)
    complete = False; t_s = time.time(); rows = []; proc = PC.OracleProc(oracle_path=ORACLE); t_oracle_start = round(time.time() - t_s, 1); T0 = time.time()
    try:
        home = proc.ask(cmd="home")["q"]
        for cell, start, need, n_max in queue:
            got = 0
            for rank in range(start, start + n_max):
                if got >= need:
                    break
                t = C["cells"][cell][rank]; sc = t["scene"]
                sg, s0 = PC.load(REPO / "data" / "eval" / SG_ROOT[t["group"]] / sc / "scene_graph.json", home)
                idl = SN.ids(sg)
                if [idl[t["a"]], idl[t["b"]]] != [t["id_a"], t["id_b"]]:
                    raise RuntimeError(f"{sc}: ids 與候選不符")
                plan_n = [dict(st, **{k: (st[k] if st[k] == "table" else idl[int(st[k][1:])]) for k in ("target", "destination") if k in st})
                          for st in t["ref_plan"]]
                rs = proc.ask(cmd="reset"); hc = proc.ask(cmd="home_check", scene=sc)
                base = dict(cell=cell, rank=rank, key=t["key"], scene=sc, a=t["a"], b=t["b"], plan=plan_n, reset=rs, home=hc)
                if not hc["valid"]:
                    rows.append(dict(base, correct=False, executable=False, fail_kind="home_violates_margin", feedback=None, trajectory=None,
                                     oracle_log=[], t=None))
                else:
                    orc = PC.Oracle(proc, sc, len(idl))
                    t1 = time.time(); ck = SN.sp_check(plan_n, sg, s0, [(t["a"], t["b"])], orc, PC)
                    rows.append(dict(base, correct=ck["correct"], executable=ck["executable"], fail_kind=ck["check_o"]["fail_kind"],
                                     feedback=ck["feedback"], trajectory=ck["check_o"]["trajectory"] if ck["correct"] else None,
                                     oracle_log=orc.log, t=round(time.time() - t1, 3)))
                got += rows[-1]["correct"]
                print(f"{cell}#{rank} {sc} correct={rows[-1]['correct']} fail={rows[-1]['fail_kind']} ({rows[-1]['t']}s)", flush=True)
        complete = True
    finally:
        OUT.write_text(json.dumps(dict(build_meta=dict(
            script="llm_label/experiments/task_design_20261115/screen_formal.py", candidates=str(CAND.relative_to(REPO)), candidates_built=built,
            checker="llm_label/plan_check_g17s_fast_round_official.py（sp_names.sp_check）", oracle=str(ORACLE.relative_to(REPO)),
            move_group="llm_label/moveit/planning_camfix_nodup_validate_lvsf_totg_launch.py", move_group_params=pv,
            ros_domain_id=os.environ.get("ROS_DOMAIN_ID"), args=vars(a), queue=queue, n=len(rows), complete=complete, t_oracle_start=t_oracle_start,
            n_scenes_preloaded=len(pre), t_total=round(time.time() - T0, 1)), rows=rows), ensure_ascii=False))


if __name__ == "__main__":
    main()
