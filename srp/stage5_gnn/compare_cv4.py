#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""compare_cv4.py — 訓練方法比較（run_methods_queue.py 第 1–3 項：學習率、precise BN、損失）結果表（使用者 2026-11-18 同意）。
輸入：srp/stage2_instances/pair_score_gnn_<tag>_es.csv（OOF，早停 P=10 權重）、loss_curve_<tag>.csv、train_meta_<tag>.json、
      logs_train_full/methods_queue.log（佇列當時依事先規則的決策，原文附上）。
分母：4667 場、29074 對（負例＝不同物體 4448、正例＝同物體 24626）；排除 nb6_scene0111、nb6_scene0056。各組對的集合與標籤逐筆斷言相同。
定義：
  逐 fold 測試 AUC＝OOF 依 GroupKFold(5, 依場景) 切回各 fold 算（同 run_methods_queue.fold_auc）。
  選點後抖動＝早停選點後至多 30 個 epoch 驗證損失（各組自己的損失）相鄰差絕對值平均（同 run_methods_queue.jitter）。
  誤併＝負例 prob＞門檻；漏併＝正例 prob≤門檻。對齊操作點＝各組門檻取到誤併數與對照組（v2cv4_pbn）在 0.9 時相同，再比漏併。
⚠ 每組 1 個種子；比較靠 5 fold 配對。
輸出：RESULT_cv4_methods.md（已存在 raise）＋印出。
"""
import csv
import json
import statistics as st
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LR = [("v2cv3_B_lr1e4", "lr 1e-4"), ("v2cv3_B", "lr 3e-4"), ("v2cv3_B_lr1e3", "lr 1e-3")]
M = [("v2cv3_B_lr1e3", "BCE、無 precise BN"), ("v2cv4_pbn", "BCE＋precise BN（對照）"),
     ("v2cv4_abce", "α 加權 BCE＋precise BN"), ("v2cv4_focal", "focal γ2 α_neg0.25＋precise BN")]
REF = "v2cv4_pbn"


def oof(tag):
    R = list(csv.DictReader(open(REPO / "srp/stage2_instances" / f"pair_score_gnn_{tag}_es.csv")))
    R.sort(key=lambda x: (x["scene"], int(x["gid_x"]), int(x["gid_y"])))
    return ([(x["scene"], x["gid_x"], x["gid_y"]) for x in R], np.array([int(x["same_obj"]) for x in R]),
            np.array([float(x["prob_V0"]) for x in R]), np.array([x["scene"] for x in R]))


def fold_auc(y, p, sc):
    return [roc_auc_score(y[te], p[te]) for _, te in GroupKFold(5).split(np.zeros(len(y)), y, groups=sc)]


def jitter(tag):
    R = list(csv.DictReader(open(HERE / f"loss_curve_{tag}.csv"))); out = []
    for r in json.loads((HERE / f"train_meta_{tag}.json").read_text())["runs"][:5]:
        v = {int(x["epoch"]): float(x["val_loss"]) for x in R if x["fold"] == str(r["fold"])}; e = r["es"]["epoch"]
        out.append(st.mean([abs(v[i] - v[i - 1]) for i in range(e + 1, min(max(v) + 1, e + 31))]))
    return out


def main():
    OUT = HERE / "RESULT_cv4_methods.md"
    if OUT.exists():
        raise FileExistsError(OUT)
    tags = sorted({t for t, _ in LR + M}); D = {t: oof(t) for t in tags}
    k0, y0, _, sc0 = D[REF]
    for t in tags:
        assert D[t][0] == k0 and (D[t][1] == y0).all(), t
    neg = y0 == 0; A = {t: fold_auc(D[t][1], D[t][2], D[t][3]) for t in tags}
    L = ["# 訓練方法比較：學習率 → precise BN → 損失函數", "",
         "腳本：`srp/stage5_gnn/compare_cv4.py`；訓練：`run_methods_queue.py`（train_cv3／train_cv4）；圖：`fig_cv4_curves.png`、`fig_cv4_valbce.png`（plot_cv4.py）。",
         f"資料：4667 場、{len(y0)} 對（負例 {int(neg.sum())}、正例 {int((~neg).sum())}）；**排除 nb6_scene0111、nb6_scene0056**。",
         "共同設定：model_v2、plateau（N=5、factor 0.5）、早停 P=10 權重、5-fold GroupKFold（依場景）、各 fold 訓練場抽 10% 驗證；各組切分相同。⚠ 每組 1 個種子。", "",
         "## 表 1 學習率（plateau、BCE、無 precise BN；逐 fold 測試 AUC）", "",
         "| 學習率 | tag | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 平均 |", "|---|---|---|---|---|---|---|---|"]
    for t, d in LR:
        L.append(f"| {d} | {t} | " + " | ".join(f"{x:.4f}" for x in A[t]) + f" | {np.mean(A[t]):.4f} |")
    L += ["", "規則（事先訂）：平均最高者；與 3e-4 差 < 0.0005 則用 3e-4 → 選 1e-3。", "",
          "## 表 2 各方法逐 fold（lr 1e-3）", "",
          "| 方法 | tag | 項目 | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 平均 |", "|---|---|---|---|---|---|---|---|---|"]
    for t, d in M:
        runs = json.loads((HERE / f"train_meta_{t}.json").read_text())["runs"][:5]; j = jitter(t)
        L.append(f"| {d} | {t} | 測試 AUC | " + " | ".join(f"{x:.4f}" for x in A[t]) + f" | {np.mean(A[t]):.4f} |")
        L.append(f"| {d} | {t} | 早停 epoch | " + " | ".join(str(r["es"]["epoch"]) for r in runs) + " | — |")
        L.append(f"| {d} | {t} | 選點驗證損失（本組損失） | " + " | ".join(f"{r['es']['val_loss']:.4f}" for r in runs) + " | — |")
        L.append(f"| {d} | {t} | 選點後抖動（本組損失） | " + " | ".join(f"{x:.4f}" for x in j) + f" | {np.mean(j):.4f} |")
    L += ["", "⚠ 驗證損失與抖動是各組自己的損失，abce／focal 刻度與 BCE 不同，只有前兩列（都是 BCE）可互比。", "",
          "## 表 3 與對照（BCE＋precise BN）逐 fold 配對", "", "| 方法 | AUC 高於對照 | 低於 | 相同（4 位小數） | 平均差 |", "|---|---|---|---|---|"]
    ra = np.round(A[REF], 4)
    for t, d in M:
        if t == REF:
            continue
        a = np.round(A[t], 4)
        L.append(f"| {d} | {int((a > ra).sum())}/5 | {int((a < ra).sum())}/5 | {int((a == ra).sum())}/5 | {np.mean(A[t]) - np.mean(A[REF]):+.4f} |")
    fp_ref = int(((D[REF][2] > 0.9) & neg).sum())
    L += ["", f"## 表 4 誤併對齊（各組門檻調到誤併 = 對照在 0.9 的 {fp_ref} 對）後的漏併", "",
          "| 方法 | 對齊門檻 | 誤併 | 漏併 | 門檻 0.9 誤併 | 門檻 0.9 漏併 |", "|---|---|---|---|---|---|"]
    for t, d in M:
        p = D[t][2]; s = np.sort(p[neg])[::-1]; thr = float(s[fp_ref])
        L.append(f"| {d} | {thr:.4f} | {int(((p > thr) & neg).sum())} / {int(neg.sum())} | {int(((p <= thr) & ~neg).sum())} / {int((~neg).sum())} | "
                 f"{int(((p > 0.9) & neg).sum())} | {int(((p <= 0.9) & ~neg).sum())} |")
    L += ["", "## 佇列決策原文（logs_train_full/methods_queue.log）", "", "```"] + \
         (HERE / "logs_train_full" / "methods_queue.log").read_text().strip().splitlines() + ["```"]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
