#!/home/cho/.pyenv/versions/llava/bin/python3
"""assemble_formal.py — 合併 screen_runs/*.json 成正式題目（TASK_SPEC.md §14，使用者 2026-11-16 確認）。
斷言：每個 run complete、candidates 版本相同、checker/oracle 相同；每格名次 0..m-1 連續無重複、key 與候選相符；
  每格 correct 恰為 k=20 且最後一個篩的題是第 20 個 correct（湊滿即停）；有候選的格全部在。
題目＝每格 correct 的 20 題（依名次）；每題帶候選欄位＋篩題結果（run 檔名、trajectory 不複製，以 run 檔為準）。
輸出：data/eval/llm_label_tasks_formal_k20/tasks.json（已存在 raise）；並印每格篩題統計。
"""
import datetime
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CAND = REPO / "data" / "eval" / "llm_label_tasks_formal_cand" / "candidates.json"
OUT = REPO / "data" / "eval" / "llm_label_tasks_formal_k20" / "tasks.json"
K = 20


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    C = json.loads(CAND.read_text())
    built = C["build_meta"]["built"]
    rows, runs = [], {}
    for f in sorted((HERE / "screen_runs").glob("*.json")):
        raw = f.read_bytes(); d = json.loads(raw); m = d["build_meta"]
        if not m["complete"] or m["candidates_built"] != built:
            raise RuntimeError(f"{f.name}: 未完成或候選版本不符")
        runs[f.name] = dict(sha256=hashlib.sha256(raw).hexdigest(), checker=m["checker"], oracle=m["oracle"], args=m["args"],
                            move_group_params=m["move_group_params"], ros_domain_id=m["ros_domain_id"])
        rows += [dict(r, run=f.name) for r in d["rows"]]
    if len({(v["checker"], v["oracle"], json.dumps(v["move_group_params"], sort_keys=True)) for v in runs.values()}) != 1:
        raise RuntimeError("各 run 的 checker／oracle／move_group 參數不同")
    cells = [c for c, n in C["build_meta"]["cell_sizes"].items() if n > 0]
    tasks, stats = [], {}
    for c in cells:
        R = sorted((r for r in rows if r["cell"] == c), key=lambda r: r["rank"])
        if [r["rank"] for r in R] != list(range(len(R))):
            raise RuntimeError(f"{c}: 名次不連續或重複")
        for r in R:
            if C["cells"][c][r["rank"]]["key"] != r["key"]:
                raise RuntimeError(f"{c}#{r['rank']}: key 不符")
        ok = [r for r in R if r["correct"]]
        if len(ok) != K or not R[-1]["correct"]:
            raise RuntimeError(f"{c}: correct {len(ok)} 或最後一題不是 correct")
        for r in ok:
            t = C["cells"][c][r["rank"]]
            tasks.append(dict(t, cell=c, rank=r["rank"], screen=dict(run=r["run"], correct=True, plan=r["plan"])))
        fk = Counter(r["fail_kind"] for r in R if not r["correct"])
        stats[c] = dict(candidates=len(C["cells"][c]), screened=len(R), correct=len(ok), fail_kinds=dict(fk))
    if set(r["cell"] for r in rows) - set(cells):
        raise RuntimeError("有不在候選格的結果")
    OUT.parent.mkdir(parents=True)
    OUT.write_text(json.dumps(dict(build_meta=dict(
        script="llm_label/experiments/task_design_20261115/assemble_formal.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        candidates=str(CAND.relative_to(REPO)), candidates_built=built, k=K, runs=runs, cell_stats=stats, n_tasks=len(tasks),
        type_counts=dict(Counter(t["type"] for t in tasks)),
        note="篩題只用 GT 場景圖＋GT 網格、official 檢查鏈檢查參考解；參考解失敗不代表題目無解（TASK_SPEC §6）"), tasks=tasks),
        ensure_ascii=False, indent=1))
    print("cell\tcand\tscreened\tcorrect\tfail_kinds")
    for c, s in stats.items():
        print(c, s["candidates"], s["screened"], s["correct"], s["fail_kinds"], sep="\t")
    print("n_tasks", len(tasks), dict(Counter(t["type"] for t in tasks)))


if __name__ == "__main__":
    main()
