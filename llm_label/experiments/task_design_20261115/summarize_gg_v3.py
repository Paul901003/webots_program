#!/home/cho/.pyenv/versions/llava/bin/python3
"""summarize_gg_v3.py — 正式題目 v3（540 題）的 G-G 規劃結果彙整（使用者 2026-11-19「照順序做」第 2 項）。★ 新檔。
輸入：
  題目：data/eval/llm_label_tasks_formal_k20_v3/tasks.json（assemble_formal_v3.py）。
  規劃結果：與 v2 相同的 539 題 → data/eval/llm_label_plan_formal_gg_v2/（plan_formal_gg_v2.py，題目 k20_v2）；
            新補的題 → data/eval/llm_label_plan_formal_gg_v3/（plan_formal_gg_v3.py --keys）。
斷言：每題恰一個結果檔（<root>/<scene>/<key16>.json）；結果檔的 task 欄位（rounds 等規劃輸出以外）與 v3 題目相同（screen 欄除外）；
  結果檔 build_meta.tasks_file 與 root 對應（v2 root＝k20_v2、v3 root＝k20_v3）；v2 root 中被 v3 移除的題不計入。
定義（讀 plan_formal_gg_v2.py 第 210–213 行）：
  最後答對＝最後一輪 correct（達成目標即停，最多 6 輪）；第 1 輪答對＝first_correct；
  任一輪可執行＝executable＝any(各輪 executable)（⚠ 不是「最後一輪可執行」）；輪數＝n_rounds。
  拿過 A＝任一輪計畫中有 pick(A 的場景圖 id)。
輸出：本目錄 RESULT_gg_v3.md（已存在 raise）。
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EVAL = REPO / "data" / "eval"
TASKS = EVAL / "llm_label_tasks_formal_k20_v3" / "tasks.json"
ROOTS = {"llm_label_plan_formal_gg_v2": "data/eval/llm_label_tasks_formal_k20_v2/tasks.json",
         "llm_label_plan_formal_gg_v3": "data/eval/llm_label_tasks_formal_k20_v3/tasks.json"}
OUT = HERE / "RESULT_gg_v3.md"
GROUPS = ["nb", "occb", "stkb"]
TYPES = ["name", "support", "direction", "conj", "neg"]


def load():
    T = json.loads(TASKS.read_text()); tasks = T["tasks"]
    if len(tasks) != 540:
        raise RuntimeError("題數不是 540")
    R = []
    for t in tasks:
        hits = [(root, EVAL / root / t["scene"] / f"{t['key'][:16]}.json") for root in ROOTS if (EVAL / root / t["scene"] / f"{t['key'][:16]}.json").exists()]
        if len(hits) != 1:
            raise RuntimeError(f"{t['scene']} {t['key'][:16]}：結果檔 {len(hits)} 個")
        root, p = hits[0]; d = json.loads(p.read_text()); rec, bm = d["task"], d["build_meta"]
        if bm["tasks_file"] != ROOTS[root]:
            raise RuntimeError(f"{p}: tasks_file {bm['tasks_file']} != {ROOTS[root]}")
        for k, v in t.items():
            if k != "screen" and rec.get(k) != v:
                raise RuntimeError(f"{p}: 欄位 {k} 與 v3 題目不同")
        R.append(dict(rec, _root=root, _file=str(p.relative_to(REPO)), _script=bm["script"], _built=bm["built"]))
    return T, R


def row(rs):
    n = len(rs)
    return [n, sum(r["correct"] for r in rs), sum(r["first_correct"] for r in rs), sum(r["executable"] for r in rs),
            f"{sum(r['n_rounds'] for r in rs) / n:.2f}"]


def pickedA(r):
    A = r["ids"][r["a"]]
    return any(any(s.get("action") == "pick" and s.get("target") == A for s in x["plan"]) for x in r["rounds"])


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    T, R = load()
    n_tot, n_ok = len(R), sum(r["correct"] for r in R)
    hdr = "| 題數 | 最後答對 | 第 1 輪答對 | 任一輪可執行 | 平均輪數 |"
    L = ["# G-G 規劃結果：正式題目 v3（540 題）", "",
         "腳本：`llm_label/experiments/task_design_20261115/summarize_gg_v3.py`（定義與斷言見檔首）。", "",
         "## 設定", "",
         "| 項目 | 內容 |", "|---|---|",
         "| 題目 | `data/eval/llm_label_tasks_formal_k20_v3/tasks.json`（540 題、27 格 × 20；v2 中 1 題篩題判錯換成同格下一題，見下） |",
         "| 場景圖（給 LLM） | GT 場景圖 v2 文字（`sp_names_formal_v2.sg_text_v2`；只有指令提到的節點帶名稱，其他 obj1…） |",
         "| LLM | Qwen/Qwen2.5-14B-Instruct，bnb 4bit nf4，遠端 RTX 5090；greedy、max_new 800；最多 6 輪（回饋重規劃） |",
         "| 檢查器 | official 鏈：`plan_check_g17s_fast_round_official`＋`llm_label/exec/grasp_oracle_formal.py`（同篩題） |",
         "| move_group | `planning_camfix_nodup_validate_lvsf_totg_launch.py`，LLM_LVSF=3.6e-4、LLM_TOTG_PATH_TOL=0.01 |",
         f"| 結果檔 | 539 題 `data/eval/llm_label_plan_formal_gg_v2/`；1 題 `data/eval/llm_label_plan_formal_gg_v3/` |",
         "| 排除場景 | nb6_scene0111、nb6_scene0056（`EXCLUDED_SCENES.json`；出題時已排除） |", "",
         f"**總計：最後答對 {n_ok}／{n_tot}（{n_ok / n_tot:.1%}）。** 限制：題目只依 GT 篩過「參考解可行」，參考解只是一種解法（TASK_SPEC §6）；每題只跑 1 次。", "",
         "## 依組", "", "| 組 " + hdr, "|---|---|---|---|---|---|"]
    for g in GROUPS:
        L.append(f"| {g} | " + " | ".join(map(str, row([r for r in R if r["group"] == g]))) + " |")
    L.append("| **全部** | " + " | ".join(map(str, row(R))) + " |")
    L += ["", "## 依格（組｜條件｜N）", "", "| 格 " + hdr, "|---|---|---|---|---|---|"]
    for c in sorted({r["cell"] for r in R}, key=lambda c: (GROUPS.index(c.split("|")[0]), c)):
        L.append(f"| {c.replace('|', '｜')} | " + " | ".join(map(str, row([r for r in R if r["cell"] == c]))) + " |")
    L += ["", "## 依描述類型", "", "| 類型 " + hdr + " 答錯 |", "|---|---|---|---|---|---|---|"]
    for ty in TYPES:
        rs = [r for r in R if r["type"] == ty]
        L.append(f"| {ty} | " + " | ".join(map(str, row(rs))) + f" | {sum(not r['correct'] for r in rs)} |")
    F = [r for r in R if not r["correct"]]
    L += ["", f"## 答錯的 {len(F)} 題", "",
          "「拿過 A」＝6 輪中任一輪計畫有 pick(A)；為否者為認錯物體（6 輪都沒拿正確的 A）。原因分類（第 3 項）尚未做。", "",
          "| # | 格 | 場景 | 類型 | 指令 | A 的 id | 任一輪可執行 | 拿過 A | 最後一輪回饋（前 120 字） |", "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(F, 1):
        fb = (r["rounds"][-1]["feedback"] or "（可執行，未達目標）").replace("|", "／")[:120]
        L.append(f"| {i} | {r['cell'].replace('|', '｜')} | {r['scene']} | {r['type']} | {r['instruction']} | {r['ids'][r['a']]} | "
                 f"{'是' if r['executable'] else '否'} | {'是' if pickedA(r) else '否'} | {fb} |")
    L += ["", f"拿過 A：{sum(pickedA(r) for r in F)} 題；沒拿過 A（認錯物體）：{sum(not pickedA(r) for r in F)} 題。", ""]
    bm = T["build_meta"]
    L += ["## v2 → v3 換題紀錄", "",
          "篩題要留下「GT 下參考解可行」的題（TASK_SPEC §6）。540 題參考解在新開的 move_group 上重檢（`rescreen_runs/rescreen540.json`）：539 題與篩題相同，1 題不同。",
          "", "| 動作 | 場景 | 格 | 名次 | 類型 | 指令 | 依據 |", "|---|---|---|---|---|---|---|"]
    v2 = {t["key"]: t for t in json.loads((EVAL / "llm_label_tasks_formal_k20_v2" / "tasks.json").read_text())["tasks"]}
    for x in bm["removed"]:
        t = v2[x["key"]]
        L.append(f"| 移除 | {t['scene']} | {t['cell'].replace('|', '｜')} | {t['rank']} | {t['type']} | {t['instruction']} | {x['reason']}；" + "、".join(f"`{e}`" for e in x["evidence"]) + " |")
    for x in bm["added"]:
        t = next(r for r in R if r["key"] == x["key"])
        L.append(f"| 補上 | {t['scene']} | {t['cell'].replace('|', '｜')} | {t['rank']} | {t['type']} | {t['instruction']} | 補篩 `{x['run']}`（新開 move_group）；規劃 {'答對' if t['correct'] else '答錯'}，{t['n_rounds']} 輪 |")
    L += ["", "被移除的題：11-16 篩題通過；之後在 3 個各自新開的 move_group 上，參考解都是放置後往上退的直線路徑只走到 90%（geo_place）。",
          "沿退回路徑逐 1 cm 用解析 IK＋碰撞檢查皆可行；退回終點手臂伸直（elbow≈0°）。11-16 為何通過無法重現（當時 move_group 可能已長時間未重啟，狀態不明）。",
          f"補篩時 #52–56 因程式錯誤被重篩（結果與原篩題逐題相同，沿用原結果）：{len(bm['duplicate_screens'])} 題。", "",
          "## 檔案", "",
          "| 用途 | 檔案 |", "|---|---|",
          "| 規劃 | `plan_formal_gg_v2.py`、`plan_formal_gg_v3.py`；log `logs/gg_v2/subset9.log`、`logs/gg_v2/full540.log`、`logs/gg_v3/newtask.log` |",
          "| 重檢／診斷 | `recheck_ref_gg_v2.py`、`replay_screen_order.py`、`rescreen_ref_gg_v2.py`、`diag_retreat_run.py`＋`llm_label/exec/grasp_oracle_formal_diagretreat.py` |",
          "| 換題 | `screen_results_v3.py`、`screen_formal_v3.py`（`screen_runs_v3/v3run01.json`）、`assemble_formal_v3.py` |",
          "| move_group 包裝 | `run_with_move_group.sh`（每次實驗新開、跑完關） |", ""]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
