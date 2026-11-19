#!/home/cho/.pyenv/versions/llava/bin/python3
"""assemble_formal_v3.py — 正式題目 v3：v2 的 540 題中，篩題判錯的題（重檢在新 move_group 上不可行）換成同格下一題（使用者 2026-11-19「好」）。★ 新檔。
抄 assemble_formal_v2.py 的規則（該檔不改）：每格依新候選順序（candidates_formal_v2）逐題走，湊滿 k=20 個 correct 前不可有未篩的候選；
  結果 (scene, a, b) 與候選相符；題目＝每格前 20 個 correct，帶新候選欄位＋篩題結果。
差別：篩題結果改用 screen_results_v3.results（v2 結果＋rescreen 覆寫＋screen_runs_v3 補篩；重複篩且結果相同者沿用原結果）。
斷言（另加）：
  - 各篩題 run（screen_runs、screen_runs_v2、screen_runs_v3）checker／oracle／move_group 參數相同；rescreen 的 oracle／move_group 參數也相同。
  - 與 v2 題目（llm_label_tasks_formal_k20_v2）相比：只差被覆寫的題與補上的題，其餘題目逐欄位相同（screen 欄除外，見下）。
  - 每題 screen.run 指向實際篩題 run；被覆寫的題不在題目內。
輸出：data/eval/llm_label_tasks_formal_k20_v3/tasks.json（已存在 raise）。
"""
import datetime
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_results_v3 as R3     # noqa: E402

REPO = HERE.parents[2]
EVAL = REPO / "data" / "eval"
CAND = EVAL / "llm_label_tasks_formal_cand_v2" / "candidates.json"
V2 = EVAL / "llm_label_tasks_formal_k20_v2" / "tasks.json"
OUT = EVAL / "llm_label_tasks_formal_k20_v3" / "tasks.json"
K = 20


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    C = json.loads(CAND.read_text()); built = C["build_meta"]["built"]
    res = R3.results(built)
    runs = {}
    for dname in ("screen_runs", "screen_runs_v2", "screen_runs_v3"):
        for f in sorted((HERE / dname).glob("*.json")):
            raw = f.read_bytes(); m = json.loads(raw)["build_meta"]
            runs[f"{dname}/{f.name}"] = dict(sha256=hashlib.sha256(raw).hexdigest(), checker=m["checker"], oracle=m["oracle"], args=m["args"],
                                            move_group_params=m["move_group_params"], ros_domain_id=m["ros_domain_id"], script=m["script"],
                                            wrapper=m.get("wrapper"))
    if len({(v["checker"], v["oracle"], json.dumps(v["move_group_params"], sort_keys=True)) for v in runs.values()}) != 1:
        raise RuntimeError("各篩題 run 的 checker／oracle／move_group 參數不同")
    v0 = next(iter(runs.values()))
    rb = json.loads(R3.RESCREEN.read_text())["build_meta"]
    if rb["oracle"] != v0["oracle"] or json.dumps(rb["move_group_params"], sort_keys=True) != json.dumps(v0["move_group_params"], sort_keys=True):
        raise RuntimeError("rescreen 的 oracle／move_group 參數與篩題不同")
    cells = [c for c, n in C["build_meta"]["cell_sizes"].items() if n > 0]
    tasks, stats = [], {}
    for c in cells:
        ok, n_walk, fk = [], 0, Counter()
        for i, t in enumerate(C["cells"][c]):
            r = res.get(t["key"])
            if r is None:
                raise RuntimeError(f"{c}#{i}: 湊滿 {K} 題前有未篩的候選")
            if (r["scene"], r["a"], r["b"]) != (t["scene"], t["a"], t["b"]):
                raise RuntimeError(f"{c}#{i}: 篩題結果與候選不符")
            n_walk += 1
            if r["correct"]:
                ok.append(dict(t, cell=c, rank=i, screen=dict(run=r["_run"], correct=True, plan=r["plan"])))
                if len(ok) == K:
                    break
            else:
                fk[r["fail_kind"]] += 1
        if len(ok) != K:
            raise RuntimeError(f"{c}: correct {len(ok)} != {K}")
        tasks += ok
        stats[c] = dict(candidates=len(C["cells"][c]), walked=n_walk, correct=K, fail_kinds=dict(fk))
    v2 = {t["key"]: t for t in json.loads(V2.read_text())["tasks"]}
    v3 = {t["key"]: t for t in tasks}
    removed, added = sorted(set(v2) - set(v3)), sorted(set(v3) - set(v2))
    ov = set(R3.overrides())
    if set(removed) != ov:
        raise RuntimeError(f"移除的題 {removed} != 被覆寫的題 {sorted(ov)}")
    for k in set(v2) & set(v3):
        a_, b_ = {x: y for x, y in v2[k].items() if x != "screen"}, {x: y for x, y in v3[k].items() if x != "screen"}
        if a_ != b_ or v2[k]["screen"]["run"] != v3[k]["screen"]["run"]:
            raise RuntimeError(f"{k}: 與 v2 不同")
    OUT.parent.mkdir(parents=True)
    OUT.write_text(json.dumps(dict(build_meta=dict(
        script="llm_label/experiments/task_design_20261115/assemble_formal_v3.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        candidates=str(CAND.relative_to(REPO)), candidates_built=built, k=K, runs=runs, cell_stats=stats, n_tasks=len(tasks),
        type_counts=dict(Counter(t["type"] for t in tasks)), base_tasks=str(V2.relative_to(REPO)),
        removed=[dict(key=k, scene=v2[k]["scene"], cell=v2[k]["cell"], reason=f"rescreen（新開 move_group）{R3.overrides()[k]['fail_kind']}",
                      evidence=["rescreen_runs/rescreen540.json", "recheck_runs/nb4_scene0421_05749e226cc01d73_n5.json",
                                "diag_runs/nb4_scene0421_05749e226cc01d73_retreat.json"]) for k in removed],
        added=[dict(key=k, scene=v3[k]["scene"], cell=v3[k]["cell"], rank=v3[k]["rank"], type=v3[k]["type"], run=v3[k]["screen"]["run"]) for k in added],
        duplicate_screens=list(R3.DUP),
        note="篩題只用 GT 場景圖＋GT 網格、official 檢查鏈檢查參考解；參考解失敗不代表題目無解（TASK_SPEC §6）；描述用 GT 場景圖 v2 方向（§16.9）；"
             "v3＝v2 加重檢覆寫（move_group 一律新開，2026-11-19 起）"), tasks=tasks), ensure_ascii=False, indent=1))
    print("removed", [(v2[k]["scene"], v2[k]["cell"]) for k in removed])
    print("added", [(v3[k]["scene"], v3[k]["cell"], v3[k]["rank"], v3[k]["type"], v3[k]["instruction"]) for k in added])
    print("n_tasks", len(tasks), dict(Counter(t["type"] for t in tasks)), "dup", len(R3.DUP))


if __name__ == "__main__":
    main()
