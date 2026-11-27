#!/usr/bin/env python3
"""make_merge_scores_mk.py — 把 GNN OOF 分數(pair_score_gnn_mk_pbn_lr1e4_es.csv)轉成 merge_gbm_guard.py 吃的每組分數檔。

★ 新檔(2026-11-26,SPEC_train_gnn_mk_20261126.md §6)。格式同 c4 用的 pair_score_c4pbnlr1e4_{stkb,occb,nb}.csv:scene,gid_x,gid_y,same_obj,prob。
prob = OOF es 權重的 prob_V0(同 c4:pair_score_c4pbnlr1e4_stkb.csv 與 v2cv4 的 es 檔逐筆相同,已查;本次 es/best 同 epoch,最多差 1e-6)。
★ pair_feats_mk_skipped.csv 的 90 條邊(一端群在長框標籤中無物體,依使用者決定不進損失,故無 OOF 分數):
  以 prob=0(永不合併)、same_obj=-1 補進,否則 merge_gbm_guard 會把「只剩這種邊」的場當 CSV 缺邊而 raise。
輸出:srp/stage2_instances/pair_score_mk_pbn_lr1e4_{stkb,occb,nb}.csv
"""
import csv
from pathlib import Path
H = Path(__file__).resolve().parent; S = H.parent / "stage2_instances"
R = list(csv.DictReader(open(S / "pair_score_gnn_mk_pbn_lr1e4_es.csv")))
B = list(csv.DictReader(open(S / "pair_score_gnn_mk_pbn_lr1e4_best.csv")))
assert [(r["scene"], r["gid_x"], r["gid_y"]) for r in R] == [(r["scene"], r["gid_x"], r["gid_y"]) for r in B]
assert max(abs(float(r["prob_V0"]) - float(b["prob_V0"])) for r, b in zip(R, B)) <= 2e-6   # es/best 同 epoch,只差四捨五入
K = list(csv.DictReader(open(H / "pair_feats_mk_skipped.csv")))
n = 0
for g in ("stkb", "occb", "nb"):
    out = S / f"pair_score_mk_pbn_lr1e4_{g}.csv"
    assert not out.exists(), out
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scene", "gid_x", "gid_y", "same_obj", "prob"])
        for r in R:
            if r["group"] == g: w.writerow([r["scene"], r["gid_x"], r["gid_y"], r["same_obj"], r["prob_V0"]]); n += 1
        for k in K:
            if k["group"] == g: w.writerow([k["scene"], k["gid_x"], k["gid_y"], -1, 0.0]); n += 1
assert n == len(R) + len(K)
print("寫出", n, "列(OOF", len(R), "+ 無標籤補 0", len(K), ")")
