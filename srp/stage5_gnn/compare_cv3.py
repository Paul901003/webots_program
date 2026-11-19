#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""compare_cv3.py — train_cv3.py 四組（A/B/C/D）× 兩種選權重規則（es／best）的比較表（使用者 2026-11-18：「abcd要一起比」）。
輸入：train_meta_v2cv3_<組>.json、train_meta_v2cv3_<組>_full.json、srp/stage2_instances/pair_score_gnn_v2cv3_<組>_<規則>.csv（OOF）。
欄位：
  表 1 每次訓練選到的 epoch 與驗證損失（fold 0–4、最終權重）。
  表 2 OOF：AUC（全體、stkb、occb、nb）；@0.9（與 GNL390 合併門檻相同）誤併＝負例 prob>0.9、漏併＝正例 prob≤0.9。
  分母：4667 場、29074 對（排除 nb6_scene0111、nb6_scene0056）。各組資料、切分相同（train_cv3 斷言）。
  ⚠ 每組只有 1 個種子；舊實驗量到同設定換種子最低驗證損失差 0.0085（RESULT_diag_sweep_gnn2.md），差距小於此不可判優劣。
組：自動找已跑完（5-fold 與最終權重的 meta、兩份 OOF 都在）的組，有幾組比幾組；也可用參數指定（./compare_cv3.py A B）。
輸出：RESULT_cv3_compare_<組串>.md（已存在 raise）＋印出。
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
G = {"A": "cosine lr3e-4", "B": "plateau(N=5) lr3e-4", "C": "cosine lr1e-4＋裁剪1.0", "D": "cosine lr3e-4＋裁剪1.0"}
def available():
    return [g for g in G if all(p.exists() for p in (HERE / f"train_meta_v2cv3_{g}.json", HERE / f"train_meta_v2cv3_{g}_full.json",
                                                     REPO / "srp/stage2_instances" / f"pair_score_gnn_v2cv3_{g}_es.csv",
                                                     REPO / "srp/stage2_instances" / f"pair_score_gnn_v2cv3_{g}_best.csv"))]


def main():
    import sys
    groups = sys.argv[1:] or available()
    if not groups:
        raise SystemExit("沒有已跑完的組")
    OUT = HERE / f"RESULT_cv3_compare_{''.join(groups)}.md"
    if OUT.exists():
        raise FileExistsError(OUT)
    L = ["# v2 GNN 四組訓練設定比較（A/B/C/D × 早停 es／全程最佳 best）", "",
         "腳本：`srp/stage5_gnn/compare_cv3.py`；訓練：`train_cv3.py`（`logs_train_full/run_cv3.sh`、`run_cv3_D.sh`）。",
         "資料：4667 場、29074 對（排除 nb6_scene0111、nb6_scene0056）；5-fold GroupKFold、各 fold 訓練場抽 10% 驗證；四組切分相同。",
         "⚠ 每組 1 個種子；同設定換種子最低驗證損失可差 0.0085（舊實驗），差距小於此不可判優劣。", "",
         "## 表 1 選到的 epoch／驗證損失（早停 es ｜ 全程最佳 best）", "",
         "| 組 | 設定 | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 最終權重 |", "|---|---|---|---|---|---|---|---|"]
    rows2 = []
    L.insert(1, f"納入的組：{'、'.join(groups)}（只含已跑完者）")
    for g, desc in ((g, G[g]) for g in groups):
        runs = json.loads((HERE / f"train_meta_v2cv3_{g}.json").read_text())["runs"] + json.loads((HERE / f"train_meta_v2cv3_{g}_full.json").read_text())["runs"]
        cells = []
        for r in runs:
            e, b = r["es"], r["best"]
            cells.append(f"ep{e['epoch']} {e['val_loss']:.4f} ｜ ep{b['epoch']} {b['val_loss']:.4f}" if e["epoch"] != b["epoch"] else f"ep{e['epoch']} {e['val_loss']:.4f}（兩者同）")
        L.append(f"| {g} | {desc} | " + " | ".join(cells) + " |")
        for rule in ("es", "best"):
            R = list(csv.DictReader(open(REPO / "srp/stage2_instances" / f"pair_score_gnn_v2cv3_{g}_{rule}.csv")))
            y = np.array([int(x["same_obj"]) for x in R]); p = np.array([float(x["prob_V0"]) for x in R]); grp = np.array([x["group"] for x in R])
            auc = {k: roc_auc_score(y[grp == k], p[grp == k]) for k in ("stkb", "occb", "nb")}
            rows2.append((g, desc, rule, len(R), roc_auc_score(y, p), auc, int(((p > 0.9) & (y == 0)).sum()), int(((p <= 0.9) & (y == 1)).sum()),
                          int((y == 0).sum()), int((y == 1).sum())))
    L += ["", "## 表 2 OOF（29074 對）", "",
          "| 組 | 設定 | 規則 | AUC 全體 | AUC stkb | AUC occb | AUC nb | 誤併 @0.9（負例 >0.9） | 漏併 @0.9（正例 ≤0.9） |",
          "|---|---|---|---|---|---|---|---|---|"]
    for g, desc, rule, n, a, auc, fp, fn, nneg, npos in rows2:
        L.append(f"| {g} | {desc} | {rule} | {a:.4f} | {auc['stkb']:.4f} | {auc['occb']:.4f} | {auc['nb']:.4f} | {fp} / {nneg} | {fn} / {npos} |")
    # 表 3 訓練方法特性（使用者 2026-11-18：比較的是方法對後續設計的幫助，不只是選出模型的準度）
    L += ["", "## 表 3 方法特性（6 次訓練＝5 fold＋最終權重）", "",
          "定義：一致＝早停與全程最佳選到同一 epoch 的次數；選點後抖動＝早停選點後 30 個 epoch 驗證損失相鄰差的平均；"
          "末段過擬合＝第 81–100 epoch 驗證損失平均 − 最低驗證損失；末段訓練損失＝第 81–100 epoch 訓練損失平均。", "",
          "| 組 | 設定 | 一致 | 選點後抖動（範圍） | 末段過擬合（平均；範圍） | 末段訓練損失（範圍） |", "|---|---|---|---|---|---|"]
    import statistics as st
    for g in groups:
        Rc = list(csv.DictReader(open(HERE / f"loss_curve_v2cv3_{g}.csv"))) + list(csv.DictReader(open(HERE / f"loss_curve_v2cv3_{g}_full.csv")))
        runs = json.loads((HERE / f"train_meta_v2cv3_{g}.json").read_text())["runs"] + json.loads((HERE / f"train_meta_v2cv3_{g}_full.json").read_text())["runs"]
        agree = sum(r["es"]["epoch"] == r["best"]["epoch"] for r in runs); jit, ovf, trl = [], [], []
        for r in runs:
            rr = [x for x in Rc if x["fold"] == str(r["fold"])]
            v = {int(x["epoch"]): float(x["val_loss"]) for x in rr}; t = [float(x["train_loss"]) for x in rr]; e = r["es"]["epoch"]
            jit.append(st.mean([abs(v[i] - v[i - 1]) for i in range(e + 1, min(max(v) + 1, e + 31))]))
            vl = [v[i] for i in sorted(v)]; ovf.append(st.mean(vl[80:]) - min(vl)); trl.append(st.mean(t[80:]))
        L.append(f"| {g} | {G[g]} | {agree}/{len(runs)} | {min(jit):.4f}–{max(jit):.4f} | {st.mean(ovf):+.4f}；{min(ovf):+.4f}–{max(ovf):+.4f} | {min(trl):.4f}–{max(trl):.4f} |")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
