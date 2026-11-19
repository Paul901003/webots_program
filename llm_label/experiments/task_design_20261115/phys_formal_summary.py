#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""phys_formal_summary.py — 正式題目 v3 的 G-G 物理模擬 5 輪彙整（TASK_SPEC §9 報告格式；使用者 2026-11-19「好」）。★ 新檔。
輸入：phys_formal_runs/full_r{0..4}_report.json（phys_formal_report.py；成功＝completed ∧ A–B 接觸點重合 ∧ cenz(A)>cenz(B)）、
  題目 data/eval/llm_label_tasks_formal_k20_v3/tasks.json（cell_stats 給篩題排除數）。
分母一律 540：規劃答錯（46 題）不進物理模擬，每輪記失敗。斷言：每輪 report 恰 494 列、key 集合相同且都在 v3 題目內。
欄位定義（TASK_SPEC §9）：
  completed（輪均）＝5 輪 completed 題數平均；success（輪均）＝5 輪成功題數平均；
  每題成功比例平均＝Σ_題（該題成功輪數／5）／題數；5/5、0/5、不穩（1–4/5）＝題數（規劃答錯的題算 0/5）；
  篩題排除數＝該格依候選順序走過、參考解沒通過的題數（assemble 的 walked − 20）。
輸出：本目錄 RESULT_phys_gg_v3.md（已存在 raise）。
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TASKS = REPO / "data" / "eval" / "llm_label_tasks_formal_k20_v3" / "tasks.json"
RUNS = HERE / "phys_formal_runs"
OUT = HERE / "RESULT_phys_gg_v3.md"
N_R, N_OK = 5, 494
GROUPS = ["nb", "occb", "stkb"]
TYPES = ["name", "support", "direction", "conj", "neg"]


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    T = json.loads(TASKS.read_text()); tasks = T["tasks"]; cs = T["build_meta"]["cell_stats"]
    keys = {t["key"] for t in tasks}
    R = []
    for k in range(N_R):
        d = json.loads((RUNS / f"full_r{k}_report.json").read_text())["rows"]
        if len(d) != N_OK or len({x["key"] for x in d}) != N_OK or not {x["key"] for x in d} <= keys:
            raise RuntimeError(f"r{k} 列數或 key 不符")
        R.append({x["key"]: x for x in d})
    if any(set(r) != set(R[0]) for r in R):
        raise RuntimeError("各輪題目不同")
    rec = {}
    for t in tasks:
        k = t["key"]
        if k in R[0]:
            rec[k] = dict(t=t, planned=True, comp=sum(R[i][k]["completed"] for i in range(N_R)), succ=sum(R[i][k]["success"] for i in range(N_R)),
                          stops=Counter(str(R[i][k]["stop"]) for i in range(N_R) if not R[i][k]["success"]),
                          why=Counter(("未完成:" + str(R[i][k]["stop"])) if not R[i][k]["completed"] else
                                      "＋".join(x for x in ("無A–B接觸" if R[i][k]["contact_ab"] == 0 else "", "A不在B上" if not R[i][k]["a_above_b"] else "") if x)
                                      for i in range(N_R) if not R[i][k]["success"]))
        else:
            rec[k] = dict(t=t, planned=False, comp=0, succ=0, stops=Counter(), why=Counter())

    def row(ts):
        rs = [rec[t["key"]] for t in ts]; n = len(rs)
        return [n, sum(r["planned"] for r in rs), f"{sum(r['comp'] for r in rs) / N_R:.1f}", f"{sum(r['succ'] for r in rs) / N_R:.1f}",
                f"{sum(r['succ'] / N_R for r in rs) / n:.1%}", sum(r["succ"] == N_R for r in rs), sum(r["succ"] == 0 for r in rs),
                sum(0 < r["succ"] < N_R for r in rs)]
    H = "| 題數 | 規劃答對 | completed（輪均） | success（輪均） | 每題成功比例平均 | 5/5 | 0/5 | 不穩（1–4/5） |"
    per_round = [sum(x["success"] for x in r.values()) for r in R]
    L = ["# G-G 物理模擬：正式題目 v3（540 題 × 5 輪）", "",
         "腳本：`llm_label/experiments/task_design_20261115/phys_formal_summary.py`（定義見檔首）。", "",
         "## 設定", "", "| 項目 | 內容 |", "|---|---|",
         "| 題目 | `data/eval/llm_label_tasks_formal_k20_v3/tasks.json`，540 題；規劃（`RESULT_gg_v3.md`）答對 494 題才進物理模擬 |",
         "| 執行 | `phys_formal_rep5.py` → `phys_formal_sync.py --fast --lift-check`（同步步進；流程與參數同 sayplan_nl_20261111/plan_exec_phys_sync.py＋plan_exec_phys.py） |",
         "| Webots | `llm_label/ros2/grasp_webots_launch.py`，每輪新開、跑完關（ROS_DOMAIN_ID 62、無 GUI） |",
         "| 軌跡 | 規劃最後一輪 official 檢查器的 trajectory（開迴路，不重新規劃） |",
         "| 碰撞體 | `sayplan_nl_20261111/collision_select.json`（24 物體），其餘原碰撞體；⚠ 071_nine_hole_peg_test 原碰撞方塊 xy 約實物 1.6 倍（同資料集拍攝與舊物理模擬，未改） |",
         "| 成功判定 | `phys_formal_report.py`＝plan_exec_phys_report.py：completed ∧ A–B 接觸點重合（1 µm）∧ cenz(A)>cenz(B)；init on 須等於場景圖 on（全部通過） |",
         "| 分母 | 一律 540；規劃答錯 46 題每輪記失敗、算 0/5 |", "",
         f"**每輪成功（494 題中）：{'、'.join(f'r{i} {n}' for i, n in enumerate(per_round))}；"
         f"以 540 為分母輪均 {sum(per_round) / N_R / 540:.1%}。**", "",
         "## 依組", "", "| 組 " + H, "|---|---|---|---|---|---|---|---|---|"]
    for g in GROUPS:
        L.append(f"| {g} | " + " | ".join(map(str, row([t for t in tasks if t["group"] == g]))) + " |")
    L.append("| **全部** | " + " | ".join(map(str, row(tasks))) + " |")
    L += ["", "## 依格（組｜條件｜N）", "", "| 格 " + H + " 篩題排除數 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in sorted({t["cell"] for t in tasks}, key=lambda c: (GROUPS.index(c.split("|")[0]), c)):
        L.append(f"| {c.replace('|', '｜')} | " + " | ".join(map(str, row([t for t in tasks if t["cell"] == c]))) + f" | {cs[c]['walked'] - 20} |")
    L += ["", "## 依描述類型", "", "| 類型 " + H, "|---|---|---|---|---|---|---|---|---|"]
    for ty in TYPES:
        L.append(f"| {ty} | " + " | ".join(map(str, row([t for t in tasks if t["type"] == ty]))) + " |")
    bad = [r for r in rec.values() if r["planned"] and r["succ"] < N_R]
    L += ["", f"## 規劃答對但物理沒有 5/5 的 {len(bad)} 題", "",
          "失敗原因欄＝各失敗輪的判定（未完成:<stop>／無A–B接觸／A不在B上）與輪數；只列事實，不推原因。", "",
          "| # | 格 | 場景 | 類型 | A → B | 計畫步數 | 成功輪數 | completed 輪數 | 失敗原因（輪數） |", "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(sorted(bad, key=lambda r: (r["succ"], r["t"]["cell"])), 1):
        t = r["t"]; x = R[0][t["key"]]
        L.append(f"| {i} | {t['cell'].replace('|', '｜')} | {t['scene']} | {t['type']} | {x['A']} → {x['B']} | {x['n_steps']} | {r['succ']}/{N_R} | "
                 f"{r['comp']}/{N_R} | {'、'.join(f'{k}×{v}' for k, v in r['why'].items())} |")
    L += ["", "## 檔案", "", "| 用途 | 檔案 |", "|---|---|",
          "| 每輪原始紀錄 | `phys_formal_runs/full_r{0..4}.json` |", "| 每輪判定 | `phys_formal_runs/full_r{0..4}_report.json` |",
          "| log | `phys_formal_runs/logs/full_r{0..4}_{launch,stdout}.log` |",
          "| 小子集（6 題 1 輪，全成功） | `phys_formal_runs/subset6_r0*.json` |", ""]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
