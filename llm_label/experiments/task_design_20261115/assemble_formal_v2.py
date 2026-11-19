#!/home/cho/.pyenv/versions/llava/bin/python3
"""assemble_formal_v2.py — 合併新候選（candidates_formal_v2）的篩題結果成正式題目 v2（使用者 2026-11-17 確認）。
抄自 assemble_formal.py（2026-11-16 版；該檔不改），差別：篩題結果依 key 對應（screen_runs/ 舊候選版本＋screen_runs_v2/ 新候選版本），
  不再要求每格名次 0..m-1 連續（舊結果的名次是舊候選順序）。
斷言：每個 run complete、候選版本正確（舊 run＝舊候選、新 run＝新候選）、checker／oracle／move_group 參數全部相同；同 key 只篩過一次；
  每格依新候選順序逐題走，在湊滿 k=20 個 correct 之前每一題都已篩（無空洞）；結果 (scene, a, b) 與候選相符；有候選的格全部在。
題目＝每格依新順序前 20 個 correct；每題帶新候選欄位（描述用 v2）＋篩題結果（run 檔、plan）。
輸出：data/eval/llm_label_tasks_formal_k20_v2/tasks.json（已存在 raise）；印每格統計與和舊 540 題的比對。
"""
import datetime
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EVAL = REPO / "data" / "eval"
CAND = EVAL / "llm_label_tasks_formal_cand_v2" / "candidates.json"
OLD_CAND = EVAL / "llm_label_tasks_formal_cand" / "candidates.json"
OLD_TASKS = EVAL / "llm_label_tasks_formal_k20" / "tasks.json"
OUT = EVAL / "llm_label_tasks_formal_k20_v2" / "tasks.json"
K = 20


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    C = json.loads(CAND.read_text()); built = C["build_meta"]["built"]
    built_old = json.loads(OLD_CAND.read_text())["build_meta"]["built"]
    res, runs = {}, {}
    for d_, want in ((HERE / "screen_runs", built_old), (HERE / "screen_runs_v2", built)):
        for f in sorted(d_.glob("*.json")):
            raw = f.read_bytes(); d = json.loads(raw); m = d["build_meta"]
            if not m["complete"] or m["candidates_built"] != want:
                raise RuntimeError(f"{f}: 未完成或候選版本不符")
            name = f"{d_.name}/{f.name}"
            runs[name] = dict(sha256=hashlib.sha256(raw).hexdigest(), checker=m["checker"], oracle=m["oracle"], args=m["args"],
                              move_group_params=m["move_group_params"], ros_domain_id=m["ros_domain_id"], script=m["script"])
            for r in d["rows"]:
                if r["key"] in res:
                    raise RuntimeError(f"{r['key']} 重複篩過")
                res[r["key"]] = dict(r, run=name)
    if len({(v["checker"], v["oracle"], json.dumps(v["move_group_params"], sort_keys=True)) for v in runs.values()}) != 1:
        raise RuntimeError("各 run 的 checker／oracle／move_group 參數不同")
    old = {t["key"]: t for t in json.loads(OLD_TASKS.read_text())["tasks"]}
    cells = [c for c, n in C["build_meta"]["cell_sizes"].items() if n > 0]
    tasks, stats = [], {}
    for c in cells:
        ok, n_scr, n_reused, fk = [], 0, 0, Counter()
        for i, t in enumerate(C["cells"][c]):
            r = res.get(t["key"])
            if r is None:
                raise RuntimeError(f"{c}#{i}: 湊滿 {K} 題前有未篩的候選")
            if (r["scene"], r["a"], r["b"]) != (t["scene"], t["a"], t["b"]):
                raise RuntimeError(f"{c}#{i}: 篩題結果與候選不符")
            n_scr += 1; n_reused += r["run"].startswith("screen_runs/")
            if r["correct"]:
                ok.append(dict(t, cell=c, rank=i, screen=dict(run=r["run"], correct=True, plan=r["plan"])))
                if len(ok) == K:
                    break
            else:
                fk[r["fail_kind"]] += 1
        if len(ok) != K:
            raise RuntimeError(f"{c}: correct {len(ok)} != {K}")
        tasks += ok
        old_c = {k for k, t in old.items() if t["cell"] == c}
        same = [t for t in ok if t["key"] in old_c]
        stats[c] = dict(candidates=len(C["cells"][c]), walked=n_scr, reused=n_reused, new_screened=n_scr - n_reused, correct=K,
                        fail_kinds=dict(fk), same_pair_as_old=len(same),
                        same_pair_desc_changed=sum(1 for t in same if t["instruction"] != old[t["key"]]["instruction"]))
    OUT.parent.mkdir(parents=True)
    OUT.write_text(json.dumps(dict(build_meta=dict(
        script="llm_label/experiments/task_design_20261115/assemble_formal_v2.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        candidates=str(CAND.relative_to(REPO)), candidates_built=built, k=K, runs=runs, cell_stats=stats, n_tasks=len(tasks),
        type_counts=dict(Counter(t["type"] for t in tasks)), old_tasks=str(OLD_TASKS.relative_to(REPO)),
        note="篩題只用 GT 場景圖＋GT 網格、official 檢查鏈檢查參考解；參考解失敗不代表題目無解（TASK_SPEC §6）；描述用 GT 場景圖 v2 方向（§16.9）"),
        tasks=tasks), ensure_ascii=False, indent=1))
    print("cell\tcand\twalked\treused\tnew_screened\tsame_pair_as_old\tdesc_changed\tfail_kinds")
    for c, s in stats.items():
        print(c, s["candidates"], s["walked"], s["reused"], s["new_screened"], s["same_pair_as_old"], s["same_pair_desc_changed"], s["fail_kinds"], sep="\t")
    print("n_tasks", len(tasks), dict(Counter(t["type"] for t in tasks)), "old", dict(Counter(t["type"] for t in old.values())))


if __name__ == "__main__":
    main()
