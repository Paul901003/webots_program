#!/home/cho/.pyenv/versions/llava/bin/python3
"""reuse_screen_v2.py — 新候選（candidates_formal_v2）沿用既有篩題結果，算每格還要新篩幾題（使用者 2026-11-17 確認；不跑 ROS/MoveIt）。
依據：篩題只依 (scene, A, B) 的參考解與舊場景圖（節點／on 與 v2 相同，candidates_formal_v2 已斷言），不讀描述 → 既有結果對同 key 仍有效。
輸入：data/eval/llm_label_tasks_formal_cand_v2/candidates.json；本目錄 screen_runs/*.json（screen_formal.py 輸出，候選版本須為舊 candidates）；
  data/eval/llm_label_tasks_formal_k20/tasks.json（舊 540 題，只用來比對）。
每格：依新候選順序（key 由小到大）逐題走，已篩 → 用既有 correct；未篩 → 記為「待篩」。
  prefix_correct＝第一個待篩之前的 correct 數（不用新篩就確定的題數，上限 20）；
  need_max＝在既有 correct 湊滿 20 之前遇到的待篩數（全部待篩都失敗時要篩的數量＝上限）；
  若既有 correct 加總不到 20，need_max 另加「既有結果用完後還需往下篩」標記 exhausted。
斷言：同一 key 只被篩過一次；run 的 key 與 (scene, a, b) 一致；所有 run 為舊候選版本且 complete。
輸出：本目錄 reuse_screen_v2.json（已存在 raise）＋ 印每格表。
"""
import datetime
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EVAL = REPO / "data" / "eval"
CAND = EVAL / "llm_label_tasks_formal_cand_v2" / "candidates.json"
OLD_CAND = EVAL / "llm_label_tasks_formal_cand" / "candidates.json"
OLD_TASKS = EVAL / "llm_label_tasks_formal_k20" / "tasks.json"
OUT = HERE / "reuse_screen_v2.json"
K = 20


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    C = json.loads(CAND.read_text()); old_built = json.loads(OLD_CAND.read_text())["build_meta"]["built"]
    res = {}
    for f in sorted((HERE / "screen_runs").glob("*.json")):
        d = json.loads(f.read_text()); m = d["build_meta"]
        if not m["complete"] or m["candidates_built"] != old_built:
            raise RuntimeError(f"{f.name}: 未完成或候選版本不符")
        for r in d["rows"]:
            if r["key"] in res:
                raise RuntimeError(f"{r['key']} 重複篩過")
            res[r["key"]] = dict(r, run=f.name)
    old_tasks = {t["key"]: t for t in json.loads(OLD_TASKS.read_text())["tasks"]}
    stats, picked = {}, []
    for c, cand in C["cells"].items():
        ok, prefix, need, gap, chosen = 0, None, 0, False, []
        for i, t in enumerate(cand):
            r = res.get(t["key"])
            if r is not None and (r["scene"], r["a"], r["b"]) != (t["scene"], t["a"], t["b"]):
                raise RuntimeError(f"{t['key']}: 篩題結果與候選不符")
            if r is None:
                if prefix is None:
                    prefix = ok
                need += 1; gap = True
                continue
            if r["correct"]:
                ok += 1
                if not gap:
                    chosen.append(dict(t, cell=c, rank=i, screen=dict(run=r["run"], correct=True, plan=r["plan"])))
                if ok == K:
                    break
        if prefix is None:
            prefix = ok
        old_in = [k for k, t in old_tasks.items() if t["cell"] == c]
        ch = {t["key"] for t in chosen}
        stats[c] = dict(candidates=len(cand), screened_available=sum(1 for t in cand if t["key"] in res),
                        prefix_correct=min(prefix, K), need_max=need, exhausted=ok < K,
                        old_tasks=len(old_in), old_tasks_still_candidate=sum(1 for k in old_in if k in {t["key"] for t in cand}),
                        chosen_same_as_old=len(ch & set(old_in)),
                        chosen_desc_changed=sum(1 for t in chosen if t["key"] in old_tasks and t["instruction"] != old_tasks[t["key"]]["instruction"]))
        picked += chosen
    OUT.write_text(json.dumps(dict(build_meta=dict(script="llm_label/experiments/task_design_20261115/reuse_screen_v2.py",
                                                  built=datetime.datetime.now().isoformat(timespec="seconds"), candidates=str(CAND.relative_to(REPO)),
                                                  candidates_built=C["build_meta"]["built"], n_screen_rows=len(res), k=K, rule=__doc__),
                                   cell_stats=stats, prefix_tasks=picked), indent=1, ensure_ascii=False))
    print("cell\tcand\tprefix_correct\tneed_max\texhausted\told_tasks\told_still_cand\tchosen_same_as_old\tdesc_changed")
    for c, s in stats.items():
        print(c, s["candidates"], s["prefix_correct"], s["need_max"], s["exhausted"], s["old_tasks"], s["old_tasks_still_candidate"],
              s["chosen_same_as_old"], s["chosen_desc_changed"], sep="\t")
    print("prefix_tasks", len(picked), dict(Counter(t["type"] for t in picked)), "need_max_total", sum(s["need_max"] for s in stats.values()))


if __name__ == "__main__":
    main()
