#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_sweep_gbm.py — GBM 的正則化診斷掃描(只跑 fold 0,只看驗證)。

★ 新檔(2026-10-11)。唯讀,不產生任何 root、不碰測試集。

為什麼:現有 GBM 的 loss 曲線不健康 —— 訓練 loss 掉到 0.006~0.009、驗證停在 0.09~0.11
  (差 10~18 倍),而且驗證在 600~900 棵後【回升】。檢查設定發現【完全沒有正則化】:
  l2_regularization 的 sklearn 預設就是 0,min_samples_leaf 是預設 20。
  本檔掃幾個正則化旋鈕,看能不能讓曲線恢復正常。

切分:外層 GroupKFold(5, groups=scene) 的 fold 0;內層 rng(0*1000+0) 按場景抽 10%
  → 訓練 3361 場 / 驗證 374 場,與 gbm_scenecv.py 和 GNN 的 train.py 完全相同。
  ⚠ 只跑 fold 0 → 結論可能不適用其他 fold,選定設定後要用全 5 fold 確認。
判讀(事前定,只看驗證):① 最低驗證 loss ② 該點的 train/val 比(越接近 1 過擬合越輕)
  ③ 驗證 loss 從最低點回升多少(越少越健康)
輸出:diag_sweep_gbm.csv(config, n_trees, train_loss, val_loss, val_auc)
用法:./diag_sweep_gbm.py [--feats pair_feats_pooled.csv]
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

H = Path(__file__).resolve().parent
H2 = H.parents[0] / "stage2_instances"
import sys
sys.path.insert(0, str(H2))
import nb_feats as NBF

FEATS11 = ["span_frac", "nest_or", "nest_dir", "cont_med", "covis",
           "div_min", "div_max", "nvox_min", "nvox_max", "nvox_ratio", "bnd_njump_deg"]
BASE = dict(learning_rate=0.06, max_depth=4, random_state=0,
            early_stopping=False, warm_start=True)
CFGS = [("baseline", {}),
        ("l2=0.1", dict(l2_regularization=0.1)),
        ("l2=1.0", dict(l2_regularization=1.0)),
        ("l2=10", dict(l2_regularization=10.0)),
        ("minleaf=100", dict(min_samples_leaf=100)),
        ("minleaf=300", dict(min_samples_leaf=300)),
        ("lr=0.02", dict(learning_rate=0.02)),
        ("depth=3", dict(max_depth=3))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="pair_feats_pooled.csv")
    ap.add_argument("--max-trees", type=int, default=1500)
    ap.add_argument("--step", type=int, default=25)
    a = ap.parse_args()
    R = list(csv.DictReader(open(H2 / a.feats)))
    cols = list(R[0].keys())
    FE = FEATS11 + ([c for c in NBF.NB_COLS if c in cols] if "deg_min" in cols else [])
    X = np.array([[NBF.fv(r[c]) for c in FE] for r in R], float)
    y = np.array([int(r["y"]) for r in R]); sc = np.array([r["scene"] for r in R])
    tr, te = list(GroupKFold(n_splits=5).split(X, y, groups=sc))[0]
    s_tr = sorted(set(sc[tr]))
    rv = np.random.default_rng(0)                       # seed*1000 + fold = 0
    nv = max(1, int(round(len(s_tr) * 0.1)))
    pick = set(rv.choice(len(s_tr), nv, replace=False).tolist())
    s_va = [s_tr[i] for i in sorted(pick)]
    s_tr2 = [s_tr[i] for i in range(len(s_tr)) if i not in pick]
    mtr, mva = np.isin(sc, s_tr2), np.isin(sc, s_va)
    med = np.nanmedian(X[mtr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isnan(X[mtr]), med, X[mtr]); Xva = np.where(np.isnan(X[mva]), med, X[mva])
    print(f"fold 0:訓練 {len(s_tr2)} 場 / {mtr.sum()} 對;驗證 {len(s_va)} 場 / {mva.sum()} 對;"
          f"特徵 {len(FE)} 欄")

    rows = []
    print("\n| 設定 | 最低驗證 loss | @ 棵數 | 該點訓練 loss | train/val 比 | "
          "1500 棵時驗證 loss | 從最低點回升 |")
    print("|---|---|---|---|---|---|---|")
    for nm, over in CFGS:
        hp = dict(BASE); hp.update(over)
        m = HistGradientBoostingClassifier(max_iter=a.step, **hp)
        t0 = time.time(); cur = []
        # ★ n=0:還沒有任何樹,模型的預測就是訓練集的類別比例 → 曲線的真正起點。
        #   先前從 25 棵才開始記,看不到起點,也看不到前 100 棵的形狀。
        p0 = float(y[mtr].mean())
        tl0 = log_loss(y[mtr], np.full(mtr.sum(), p0), labels=[0, 1])
        vl0 = log_loss(y[mva], np.full(mva.sum(), p0), labels=[0, 1])
        cur.append((0, tl0, vl0, 0.5)); rows.append((nm, 0, tl0, vl0, 0.5))
        # 前 100 棵每 5 棵記一次(下降最劇烈),之後每 a.step 棵
        grid = list(range(5, 101, 5)) + list(range(a.step, a.max_trees + 1, a.step))
        grid = sorted(set(g for g in grid if g > 0))
        for n in grid:
            m.set_params(max_iter=n); m.fit(Xtr, y[mtr])
            tl = log_loss(y[mtr], m.predict_proba(Xtr)[:, 1])
            vl = log_loss(y[mva], m.predict_proba(Xva)[:, 1])
            va = roc_auc_score(y[mva], m.predict_proba(Xva)[:, 1])
            cur.append((n, tl, vl, va)); rows.append((nm, n, tl, vl, va))
        c = np.array(cur); i = int(c[:, 2].argmin())
        print(f"| {nm} | **{c[i,2]:.4f}** | {int(c[i,0])} | {c[i,1]:.4f} | "
              f"{c[i,2]/c[i,1]:.1f} 倍 | {c[-1,2]:.4f} | +{c[-1,2]-c[i,2]:.4f} |", flush=True)
    with open(H / "diag_sweep_gbm.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["config", "n_trees", "train_loss", "val_loss", "val_auc"])
        for r_ in rows:
            w.writerow([r_[0], r_[1], f"{r_[2]:.6f}", f"{r_[3]:.6f}", f"{r_[4]:.6f}"])
    print(f"\n[存檔] {H/'diag_sweep_gbm.csv'}")


if __name__ == "__main__":
    main()
