#!/usr/bin/env python3
"""make_merge_scores_v3.py — v3 OOF 分數(pair_score_gnn_v3_pbn_lr1e4_es.csv)→ merge_gbm_guard.py 吃的每組分數檔(scene,gid_x,gid_y,same_obj,prob)。
★ 新檔(2026-11-27)。所有 Voronoi 邊都有分數(含 same_obj = −1 無物體;推論時照樣打分),不需補值。輸出 srp/stage2_instances/pair_score_v3_pbn_lr1e4_{stkb,occb,nb}.csv。"""
import csv
from pathlib import Path
S = Path(__file__).resolve().parents[1] / "stage2_instances"
R = list(csv.DictReader(open(S / "pair_score_gnn_v3_pbn_lr1e4_es.csv"))); n = 0
for g in ("stkb", "occb", "nb"):
    out = S / f"pair_score_v3_pbn_lr1e4_{g}.csv"; assert not out.exists(), out
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scene", "gid_x", "gid_y", "same_obj", "prob"])
        for r in R:
            if r["group"] == g: w.writerow([r["scene"], r["gid_x"], r["gid_y"], r["same_obj"], r["prob_V0"]]); n += 1
assert n == len(R); print("寫出", n)
