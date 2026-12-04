#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""split_pair_score.py — 把 train_v3_malis.py 的交叉驗證邊分數依組別拆成 merge_gbm_guard.py 讀的格式。

★ 新檔(2026-12-04):由暫存區執行腳本裡的內嵌程式原樣搬入(使用者要求正式模型的流程全進 repo)。
拿什麼:srp/stage2_instances/pair_score_gnn_<SRC>_es.csv(scene,group,gid_x,gid_y,same_obj,prob_V0;早停權重的 OOF 分數)
做什麼:依 group 拆,prob_V0 改名 prob;列順序不變。
輸出(已存在 raise):srp/stage2_instances/pair_score_<DST>_{stkb,occb,nb}.csv(scene,gid_x,gid_y,same_obj,prob)
用法:split_pair_score.py <SRC 標籤,如 occmalisBCEmpdp005_pbn_lr1e4> <DST 標籤>
"""
import csv, sys
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "stage2_instances"
SRC, DST = sys.argv[1], sys.argv[2]
R = list(csv.DictReader(open(D / f"pair_score_gnn_{SRC}_es.csv")))
for g in ("stkb", "occb", "nb"):
    out = D / f"pair_score_{DST}_{g}.csv"
    if out.exists(): raise FileExistsError(out)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scene", "gid_x", "gid_y", "same_obj", "prob"])
        for r in R:
            if r["group"] == g: w.writerow([r["scene"], r["gid_x"], r["gid_y"], r["same_obj"], r["prob_V0"]])
    print(g, out.name)
