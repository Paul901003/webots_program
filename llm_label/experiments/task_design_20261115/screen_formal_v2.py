#!/home/cho/.pyenv/versions/llava/bin/python3
"""screen_formal_v2.py — 新候選（candidates_formal_v2）的篩題：沿用既有結果、只篩沒篩過的 key（使用者 2026-11-17 確認）。
抄自 screen_formal.py（2026-11-16 版；該檔不改）。每題的判定流程（reset → home_check → sp_names.sp_check、ref_plan 轉名稱、
  goals＝[(a, b)]、checker plan_check_g17s_fast_round_official、oracle grasp_oracle_formal、move_group 參數斷言、篩題場景圖＝舊場景圖）一字不差。
差別只在「哪些題要篩」：
  既有結果＝screen_runs/*.json（舊候選版本）＋ screen_runs_v2/*.json（本檔輸出，新候選版本），依 key 對應；同 key 出現兩次 raise。
  每格依新候選順序（key 由小到大）逐題走：已篩 → 沿用；未篩 → 本次篩；（沿用＋本次）correct 數達 --k 即停；
  --max 限制本次每格最多篩幾題；候選用完即停。
依據：篩題只依 (scene, A, B) 的參考解與舊場景圖，不讀描述；candidates_formal_v2 已斷言 v2 與舊場景圖節點／on 相同、新舊共同候選的條件與參考解相同。
輸出：本目錄 screen_runs_v2/<out>（已存在 raise）；rows 帶新候選名次 rank 與 key。
用法：screen_formal_v2.py --cells nb|both_clear|N4,... --k 20 [--max N] --out v2run01.json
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

CAND = REPO / "data" / "eval" / "llm_label_tasks_formal_cand_v2" / "candidates.json"
OLD_CAND = REPO / "data" / "eval" / "llm_label_tasks_formal_cand" / "candidates.json"
ORACLE = REPO / "llm_label" / "exec" / "grasp_oracle_formal.py"
RUNS_OLD = HERE / "screen_runs"
RUNS = HERE / "screen_runs_v2"
SG_ROOT = {"nb": "llm_label_sg_formal_world", "occb": "llm_label_sg_formal_world", "stkb": "llm_label_sg_stkb_world"}


def prev_results(built_new):
    """{key: row}；舊 run 須為舊候選版本、新 run 須為新候選版本，皆 complete。"""
    built_old = json.loads(OLD_CAND.read_text())["build_meta"]["built"]
    res = {}
    for d_, want in ((RUNS_OLD, built_old), (RUNS, built_new)):
        for f in sorted(d_.glob("*.json")):
            d = json.loads(f.read_text()); m = d["build_meta"]
            if m["candidates_built"] != want or not m["complete"]:
                raise RuntimeError(f"{f}: 候選版本不符或未完成（中斷的 run 要先處理）")
            for r in d["rows"]:
                if r["key"] in res:
                    raise RuntimeError(f"{r['key']} 重複篩過")
                res[r["key"]] = dict(r, _run=f"{d_.name}/{f.name}")
    return res


def check_mg():
    pv = {}
    for name in ("ompl.ur5e_arm.longest_valid_segment_fraction", "ompl.totg.path_tolerance"):
        pv[name] = subprocess.run(["ros2", "param", "get", "/move_group", name], capture_output=True, text=True).stdout.strip()
    if "0.00036" not in pv["ompl.ur5e_arm.longest_valid_segment_fraction"] or "0.01" not in pv["ompl.totg.path_tolerance"]:
        raise RuntimeError(f"move_group 參數不符：{pv}")
    return pv


def todo(C, cell, res, k, n_max):
    """回傳本格要篩的名次清單（假設全部失敗時的上限，受 n_max 限制）與目前沿用的 correct 數。"""
    cand = C["cells"][cell]; ok, out = 0, []
    for i, t in enumerate(cand):
        r = res.get(t["key"])
        if r is not None:
            if (r["scene"], r["a"], r["b"]) != (t["scene"], t["a"], t["b"]):
                raise RuntimeError(f"{cell}#{i}: 既有結果與候選不符")
            ok += r["correct"]
            if ok >= k:
                break
        else:
            if n_max is not None and len(out) >= n_max:
                break
            out.append(i)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True); ap.add_argument("--k", type=int, default=20); ap.add_argument("--max", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    OUT = RUNS / a.out
    if OUT.exists():
        raise FileExistsError(OUT)
    C = json.loads(CAND.read_text())
    built = C["build_meta"]["built"]
    res = prev_results(built)
    queue = {cell: todo(C, cell, res, a.k, a.max) for cell in a.cells.split(",")}
    pv = check_mg()
    pre = sorted({C["cells"][cell][i]["scene"] for cell, idx in queue.items() for i in idx})
    os.environ["ORACLE_PRELOAD"] = ",".join(pre)
    complete = False; t_s = time.time(); rows = []; proc = PC.OracleProc(oracle_path=ORACLE); t_oracle_start = round(time.time() - t_s, 1); T0 = time.time()
    try:
        home = proc.ask(cmd="home")["q"]
        for cell in queue:
            cand = C["cells"][cell]; ok = 0
            for rank, t in enumerate(cand):
                if ok >= a.k:
                    break
                r = res.get(t["key"])
                if r is not None:
                    ok += r["correct"]; continue
                if rank not in queue[cell]:
                    break                     # 超過 --max
                sc = t["scene"]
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
                ok += rows[-1]["correct"]
                print(f"{cell}#{rank} {sc} correct={rows[-1]['correct']} fail={rows[-1]['fail_kind']} ({rows[-1]['t']}s) ok={ok}", flush=True)
        complete = True
    finally:
        OUT.write_text(json.dumps(dict(build_meta=dict(
            script="llm_label/experiments/task_design_20261115/screen_formal_v2.py", candidates=str(CAND.relative_to(REPO)), candidates_built=built,
            checker="llm_label/plan_check_g17s_fast_round_official.py（sp_names.sp_check）", oracle=str(ORACLE.relative_to(REPO)),
            move_group="llm_label/moveit/planning_camfix_nodup_validate_lvsf_totg_launch.py", move_group_params=pv,
            ros_domain_id=os.environ.get("ROS_DOMAIN_ID"), args=vars(a), queue=queue, n=len(rows), complete=complete, t_oracle_start=t_oracle_start,
            n_scenes_preloaded=len(pre), t_total=round(time.time() - T0, 1)), rows=rows), ensure_ascii=False))


if __name__ == "__main__":
    main()
