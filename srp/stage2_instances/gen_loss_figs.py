#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_loss_figs.py — 五個模型各自的訓練/驗證 loss 圖(一個模型一張,不跨模型比)。

★ 新檔(2026-10-11)。唯讀,只讀既有曲線 CSV,不重訓。

為什麼一個模型一張:loss 曲線是看【這個模型自己】訓練得正不正常(有沒有分岔、何時平、
  有沒有過擬合)。

★ 2026-10-11 更正:五個模型的驗證集【是同一批 374 個場景】(同一個 rng(seed*1000+fold)、
  同一個排序、同一個抽法,已逐 fold 驗證場數相同),loss 也是同一個 BCE
  → **驗證 loss 的數值可以跨面板比較**。先前這裡寫「不可跨面板比 loss」是錯的,
  那句話是在切分還不一致時寫的。
  **不可比的只有 x 軸**:GBM 是樹數、GNN 是 epoch,「訓練了多少」不是同一個量。

★ 五個模型的訓練/驗證/測試切分【完全相同】(2026-10-11 對齊後):
  外層 GroupKFold(5, groups=scene),確定性,五者同一組 fold(實測相同)
  內層 rng(seed*1000+fold) 從訓練場按【場景】抽 10%(train.py:182-186 / gbm_scenecv.py 同一段)
  每 fold:訓練 3361~3362 場 / 驗證 374 場 / 測試 933~934 場
  → 五張圖的驗證集是同一批場景,所以【圖內】的 train/val 間距可以互相參照形狀。
  ⚠ 但 loss 的絕對值仍不可直接比:GBM 的 x 是樹數、GNN 的 x 是 epoch,
    兩者「訓練了多少」不是同一個量。

拿什麼:
  gbm_curve.csv    11 欄 GBM(gbm_scenecv.py)   欄位 fold,n_trees,train_loss,val_loss,val_auc
  gbm_curve19.csv  19 欄 GBM(同上)
  ../stage5_gnn/loss_curve_{cosine,const,plateau}.csv  三個 GNN
                   欄位 fold,epoch,train_loss,val_loss,val_auc,n_val_scene,lr
一致性檢查(不過就 raise):每份 CSV 的 fold 必須是 0~4;驗證場數必須是 374。
輸出:loss_figs.png(2×3 面板,最後一格放說明)、loss_summary.csv
用法:./gen_loss_figs.py
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
G5 = H.parents[0] / "stage5_gnn"
SRC = [("GBM 11 feats", H / "gbm_curve.csv", "n_trees"),
       ("GBM 19 feats", H / "gbm_curve19.csv", "n_trees"),
       ("GNN cosine", G5 / "loss_curve_cosine.csv", "epoch"),
       ("GNN plateau", G5 / "loss_curve_plateau.csv", "epoch"),
       ("GNN const", G5 / "loss_curve_const.csv", "epoch")]


def load(p, xkey):
    R = list(csv.DictReader(open(p)))
    if sorted({int(r["fold"]) for r in R}) != [0, 1, 2, 3, 4]:
        raise SystemExit(f"[FAIL] {p.name}: fold 不是 0~4")
    if "n_val_scene" in R[0]:
        nv = {int(r["n_val_scene"]) for r in R}
        if nv != {374}:
            raise SystemExit(f"[FAIL] {p.name}: 驗證場數 {nv},期望 374")
    out = {}
    for f in range(5):
        rs = [r for r in R if int(r["fold"]) == f]
        out[f] = (np.array([float(r[xkey]) for r in rs]),
                  np.array([float(r["train_loss"]) for r in rs]),
                  np.array([float(r["val_loss"]) for r in rs]),
                  np.array([float(r["val_auc"]) if r["val_auc"] else np.nan for r in rs]))
    return out


fig, axes = plt.subplots(2, 3, figsize=(16, 8))
rows = []
for k, (name, p, xk) in enumerate(SRC):
    ax = axes[k // 3][k % 3]
    D = load(p, xk)
    for f in range(5):
        x, tr, vl, va = D[f]
        ax.plot(x, tr, color=f"C{f}", lw=1.1, alpha=.9)
        ax.plot(x, vl, color=f"C{f}", lw=1.1, ls="--", alpha=.9)
        i = int(np.argmin(vl))
        ax.plot(x[i], vl[i], "o", color=f"C{f}", ms=4)
        rows.append((name, f, float(x[i]), float(vl[i]), float(tr[i]),
                     float(tr[-1]), float(vl[-1]), float(np.nanmax(va))))
    ax.set_yscale("log"); ax.set_xlabel(xk); ax.set_ylabel("BCE loss")
    ax.set_title(f"{name}\nsolid=train  dashed=val  dot=val min", fontsize=10)
    ax.grid(alpha=.25)
axes[1][2].axis("off")
axes[1][2].text(0.02, 0.98,
                "All five models share the SAME split:\n"
                "  outer  GroupKFold(5, groups=scene), deterministic\n"
                "  inner  rng(seed*1000+fold) -> 10% of train SCENES\n"
                "  per fold: train 3361-3362 / val 374 / test 933-934 scenes\n\n"
                "Read each panel on its own:\n"
                "  - gap between solid and dashed = overfitting\n"
                "  - dot = lowest val loss (GBM uses it to pick n_trees)\n\n"
                "VAL LOSS IS COMPARABLE across panels:\n"
                "  all five use the SAME 374 validation scenes\n"
                "  and the same BCE -> values are on the same scale.\n\n"
                "The X-AXIS is NOT comparable:\n"
                "  GBM = trees, GNN = epochs.\n"
                "  'How much training' is not the same quantity.",
                va="top", ha="left", fontsize=9, family="monospace")
fig.tight_layout()
fig.savefig(H / "loss_figs.png", dpi=130)

with open(H / "loss_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["model", "fold", "x_at_val_min", "val_loss_min", "train_loss_at_val_min",
                "train_loss_last", "val_loss_last", "val_auc_max"])
    for r in rows:
        w.writerow([r[0], r[1]] + [f"{v:.6g}" for v in r[2:]])

print("| 模型 | 驗證 loss 最低點的 x(五 fold) | 最低驗證 loss(平均) | "
      "該點的訓練 loss(平均) | 最終 train/val 比(平均) |")
print("|---|---|---|---|---|")
for name, _p, _x in SRC:
    rs = [r for r in rows if r[0] == name]
    print(f"| {name} | {', '.join(str(int(r[2])) for r in rs)} | "
          f"{np.mean([r[3] for r in rs]):.4f} | {np.mean([r[4] for r in rs]):.4f} | "
          f"{np.mean([r[6]/r[5] for r in rs]):.1f} 倍 |")
print(f"\n[存檔] {H/'loss_figs.png'}\n[存檔] {H/'loss_summary.csv'}")
