#!/home/cho/.pyenv/versions/llava/bin/python3
"""replay_screen_order.py — 重現 screen_formal.py 某次 run 的「預載＋檢查順序」，看結果是否隨同程序先前檢查而變（使用者 2026-11-19「查」）。★ 新檔。
對象：--run（screen_runs/ 下的 json）＋--upto（重跑該 run 前幾筆 rows，依原順序）。
做法：與 screen_formal.py 第 81–113 行相同（同候選檔、同 ORACLE_PRELOAD 計算方式、同 oracle、同 sp_names.sp_check）；
  另記每筆 place 的 oracle 細節（gate／stage／fraction），並與原 run 的 correct／fail_kind 逐筆對照。不改任何判定。
ORACLE_PRELOAD：依原 run 的 build_meta.queue 重算（同 screen_formal.py 第 83 行），並斷言場景數＝原 n_scenes_preloaded。
輸出：replay_runs/<run 名>_upto<N>.json（已存在 raise）。
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--upto", type=int, required=True)
    a = ap.parse_args()
    run = json.loads((HERE / "screen_runs" / a.run).read_text()); bm = run["build_meta"]
    out = HERE / "replay_runs" / f"{Path(a.run).stem}_upto{a.upto}.json"
    if out.exists():
        raise FileExistsError(out)
    C = json.loads(SCR.CAND.read_text())
    if C["build_meta"]["built"] != bm["candidates_built"]:
        raise RuntimeError("候選檔版本與原 run 不同")
    pre = sorted({C["cells"][cell][i]["scene"] for cell, s, need, n in bm["queue"] for i in range(s, s + n)})
    if len(pre) != bm["n_scenes_preloaded"]:
        raise RuntimeError(f"預載場景數 {len(pre)} ≠ 原 {bm['n_scenes_preloaded']}")
    pv = SCR.check_mg()
    os.environ["ORACLE_PRELOAD"] = ",".join(pre)
    proc = PC.OracleProc(oracle_path=SCR.ORACLE); rows = []
    try:
        home = proc.ask(cmd="home")["q"]
        for orig in run["rows"][:a.upto]:
            t = C["cells"][orig["cell"]][orig["rank"]]; sc = t["scene"]
            if t["key"] != orig["key"]:
                raise RuntimeError("key 不符")
            sg, s0 = PC.load(REPO / "data" / "eval" / SCR.SG_ROOT[t["group"]] / sc / "scene_graph.json", home)
            idl = SN.ids(sg)
            plan_n = [dict(st, **{k: (st[k] if st[k] == "table" else idl[int(st[k][1:])]) for k in ("target", "destination") if k in st})
                      for st in t["ref_plan"]]
            proc.ask(cmd="reset"); hc = proc.ask(cmd="home_check", scene=sc)
            if not hc["valid"]:
                rows.append(dict(rank=orig["rank"], scene=sc, correct=False, fail_kind="home_violates_margin", orig_correct=orig["correct"],
                                 orig_fail=orig["fail_kind"])); continue
            orc = PC.Oracle(proc, sc, len(idl)); t1 = time.time()
            ck = SN.sp_check(plan_n, sg, s0, [(t["a"], t["b"])], orc, PC)
            pl = [dict(gate=e.get("gate"), ok=e.get("ok"), attempts=[{k: x.get(k) for k in ("gate", "stage", "fraction", "error_code", "precheck")}
                                                                     for x in e.get("attempts", [])]) for e in orc.log if e.get("cmd") == "place"]
            rows.append(dict(rank=orig["rank"], scene=sc, correct=ck["correct"], fail_kind=ck["check_o"]["fail_kind"], place=pl,
                             orig_correct=orig["correct"], orig_fail=orig["fail_kind"], t=round(time.time() - t1, 3)))
            r = rows[-1]
            print(f"#{r['rank']} {sc} 現在 correct={r['correct']} fail={r['fail_kind']} ｜ 原 correct={r['orig_correct']} fail={r['orig_fail']} "
                  f"｜ place={json.dumps(pl, ensure_ascii=False)[:200]}", flush=True)
    finally:
        proc.close()
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(rows=rows, build_meta=dict(
        script="llm_label/experiments/task_design_20261115/replay_screen_order.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        run=a.run, upto=a.upto, n_preload=len(pre), oracle=str(SCR.ORACLE.relative_to(REPO)), move_group_params=pv,
        ros_domain_id=os.environ.get("ROS_DOMAIN_ID"))), indent=1, ensure_ascii=False))
    print("寫入", out)


if __name__ == "__main__":
    main()
