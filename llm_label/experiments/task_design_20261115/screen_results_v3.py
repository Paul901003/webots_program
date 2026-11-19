"""screen_results_v3.py — 正式題目 v3 用的篩題結果（使用者 2026-11-19「好」：篩題判錯的題要換掉）。★ 新檔。
＝screen_formal_v2.prev_results（screen_runs/ 舊候選＋screen_runs_v2/ 新候選）
  ＋重檢覆寫：rescreen_runs/rescreen540.json（540 題參考解在新開 move_group 上重檢）中 correct=False 的題，覆寫原結果為 correct=False
    （原結果必須是 correct=True，否則 raise；覆寫列帶 override=True、_run＝rescreen 檔、原 run 記在 orig_run）
  ＋screen_runs_v3/*.json（screen_formal_v3.py 的補篩；candidates_built 須為新候選版本、complete、不可與既有 key 重複）。
依據：nb4_scene0421（key 05749e22…）11-16 篩題 correct，但在 3 個新開 move_group 上 10+1+1 次皆 geo_place
  （recheck_runs/、rescreen_runs/、diag_runs/：放置後退回終點手臂伸直，elbow≈0°，MoveIt 直線路徑停在 90%）。
"""
import json
from pathlib import Path

import screen_formal_v2 as S2

HERE = Path(__file__).resolve().parent
_PREV_V2 = S2.prev_results          # import 時先存原函式（screen_formal_v3 會把 S2.prev_results 換成本檔 results）
_RUNS_V2 = S2.RUNS                  # 同理先存 screen_runs_v2 路徑（screen_formal_v3 會把 S2.RUNS 換成 screen_runs_v3）
RESCREEN = HERE / "rescreen_runs" / "rescreen540.json"
RUNS_V3 = HERE / "screen_runs_v3"


def overrides():
    d = json.loads(RESCREEN.read_text())
    if not d["build_meta"]["complete"] or len(d["rows"]) != 540:
        raise RuntimeError("rescreen540 未完成")
    return {r["key"]: r for r in d["rows"] if not r["correct"]}


DUP = []                            # 重複篩且結果相同的列（results() 每次呼叫重設）


def results(built_new):
    DUP.clear()
    cur = S2.RUNS
    S2.RUNS = _RUNS_V2                # v2 結果一律讀 screen_runs_v2（2026-11-19 修正：曾因 RUNS 被換而漏讀 v2，v3run01 重篩了 #52–56）
    try:
        res = _PREV_V2(built_new)
    finally:
        S2.RUNS = cur
    for k, r in overrides().items():
        if k not in res or not res[k]["correct"]:
            raise RuntimeError(f"{k}: 覆寫對象不存在或原本就不通過")
        res[k] = dict(res[k], correct=False, executable=False, fail_kind=r["fail_kind"], feedback=r["feedback"], override=True,
                      orig_run=res[k]["_run"], _run=f"rescreen_runs/{RESCREEN.name}")
    for f in sorted(RUNS_V3.glob("*.json")) if RUNS_V3.exists() else []:
        d = json.loads(f.read_text()); m = d["build_meta"]
        if m["candidates_built"] != built_new or not m["complete"]:
            raise RuntimeError(f"{f}: 候選版本不符或未完成")
        for r in d["rows"]:
            if r["key"] in res:                 # 重複篩（v3run01 的 #52–56）：判定須與原結果相同，沿用原結果
                o = res[r["key"]]
                if o.get("override") or (o["correct"], o["fail_kind"]) != (r["correct"], r["fail_kind"]):
                    raise RuntimeError(f"{r['key']} 重複篩過且結果不同：原 {o['correct']}/{o['fail_kind']} 新 {r['correct']}/{r['fail_kind']}")
                DUP.append(dict(key=r["key"], rank=r["rank"], scene=r["scene"], run=f"{RUNS_V3.name}/{f.name}", orig_run=o["_run"]))
                continue
            res[r["key"]] = dict(r, _run=f"{RUNS_V3.name}/{f.name}")
    return res
