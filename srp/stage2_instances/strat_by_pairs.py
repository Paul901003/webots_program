#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""strat_by_pairs.py — 依「每場 GT on 對數」分層,比較舊 stack 與新 stkb 的沒分開率/找到率。

動機(2026-09-30):stkb 整體沒分開率 26.2% vs 舊 303 場 6.9%,但兩批母體的堆疊密度不同
  (舊 stack 每場 0.48 對、stkb 每場 1.22 對),不能直接比。本檔把兩批都依每場 on 對數分層,
  看同一層(例如都只有 1 對)的沒分開率是否接近 —— 若接近,則差異來自密度而非方法。
  ⚠ 這只是【分層比較】,不是因果證明。

輸入:match_eval_v2 的逐場景 CSV(欄位 scene, n_obj, n_found, n_miss, n_extra, n_inst,
      rep_iou, n_pair, n_nosep, miss),不重算任何東西。
  舊:match_eval_v2_srp_hull_divB_t50_reNNfpSd_am1_perscene.csv         (303 場,取 stack* 子集)
  新:match_eval_v2_srp_hull_divB_t50_reNNfpSd_am1_stkb_perscene.csv    (1562 場)
輸出:僅印,不存檔。
用法: ./strat_by_pairs.py
"""
import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = "match_eval_v2_srp_hull_divB_t50_reNNfpSd_am1_perscene.csv"
NEW = "match_eval_v2_srp_hull_divB_t50_reNNfpSd_am1_stkb_perscene.csv"


def load(fn, keep=None):
    rows = list(csv.DictReader(open(HERE / fn)))
    return [r for r in rows if keep is None or keep(r["scene"])]


def strat(rows, label):
    G = defaultdict(lambda: defaultdict(int))
    for r in rows:
        k = int(r["n_pair"])
        for f in ("n_obj", "n_found", "n_pair", "n_nosep"):
            G[k][f] += int(r[f])
        G[k]["n"] += 1
    print(f"\n### {label}(共 {len(rows)} 場)")
    print("| 每場 on 對數 | 場數 | GT物體 | 找到率 | on對 | 沒分開 | 沒分開率 |")
    print("|---|---|---|---|---|---|---|")
    for k in sorted(G):
        d = G[k]
        ns = f"{d['n_nosep']/d['n_pair']*100:.1f}%" if d["n_pair"] else "–"
        print(f"| {k} | {d['n']} | {d['n_obj']} | {d['n_found']/max(d['n_obj'],1)*100:.1f}% | "
              f"{d['n_pair']} | {d['n_nosep']} | {ns} |")
    return G


o = strat(load(OLD, lambda s: s.startswith("stack")), "舊 303 場的 stack 子集")
n = strat(load(NEW), "新 stkb")
print("\n### 同層直接對照(只列兩邊都有資料的層)")
print("| 每場 on 對數 | 舊 stack 場數 | 舊 沒分開率 | stkb 場數 | stkb 沒分開率 |")
print("|---|---|---|---|---|")
for k in sorted(set(o) & set(n)):
    a, b = o[k], n[k]
    fa = f"{a['n_nosep']/a['n_pair']*100:.1f}%" if a["n_pair"] else "–"
    fb = f"{b['n_nosep']/b['n_pair']*100:.1f}%" if b["n_pair"] else "–"
    print(f"| {k} | {a['n']} | {fa} | {b['n']} | {fb} |")
