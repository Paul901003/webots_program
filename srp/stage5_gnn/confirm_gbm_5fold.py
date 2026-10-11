#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""confirm_gbm_5fold.py — 用全 5 fold 確認 GBM 的超參選擇(只看驗證,不碰測試)。

★ 新檔(2026-10-11)。唯讀,不產生任何 root、**不計算也不輸出任何測試集的數字**。

為什麼:diag_sweep_gbm.py 只跑 fold 0,minleaf=100(0.1132)比 baseline(0.1152)好 1.74%
  —— 單 fold 的 1.74% 不足以下結論。本檔用全 5 fold 重跑,看這個差距穩不穩定。

切分:外層 GroupKFold(5, groups=scene);內層 rng(seed*1000+fold) 按場景抽 10%
  —— 與 gbm_scenecv.py 和 srp/stage5_gnn/train.py 完全相同。
判讀(事前定):逐 fold 的最低驗證 loss,比「該設定贏 baseline 的 fold 數」與平均差。
  ⚠ 只有 5 個 fold,不做顯著性檢定;看方向是否一致。
輸出:confirm_gbm_5fold.csv(config, fold, best_n_trees, best_val_loss)
用法:./confirm_gbm_5fold.py [--feats pair_feats_pooled.csv]
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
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
CFGS = [("baseline", {}, 1500),
        ("minleaf=100", dict(min_samples_leaf=100), 1500),
        ("lr=0.02", dict(learning_rate=0.02), 3000)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="pair_feats_pooled.csv")
    ap.add_argument("--step", type=int, default=25)
    a = ap.parse_args()
    R = list(csv.DictReader(open(H2 / a.feats)))
    cols = list(R[0].keys())
    FE = FEATS11 + ([c for c in NBF.NB_COLS if c in cols] if "deg_min" in cols else [])
    X = np.array([[NBF.fv(r[c]) for c in FE] for r in R], float)
    y = np.array([int(r["y"]) for r in R]); sc = np.array([r["scene"] for r in R])
    folds = list(GroupKFold(n_splits=5).split(X, y, groups=sc))
    res = {nm: [] for nm, _o, _m in CFGS}
    rows = []
    t0 = time.time()
    for fi, (tr, te) in enumerate(folds):
        s_tr = sorted(set(sc[tr]))
        rv = np.random.default_rng(0 * 1000 + fi)
        pick = set(rv.choice(len(s_tr), max(1, int(round(len(s_tr) * 0.1))),
                             replace=False).tolist())
        s_va = [s_tr[i] for i in sorted(pick)]
        s_tr2 = [s_tr[i] for i in range(len(s_tr)) if i not in pick]
        mtr, mva = np.isin(sc, s_tr2), np.isin(sc, s_va)
        med = np.nanmedian(X[mtr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xtr = np.where(np.isnan(X[mtr]), med, X[mtr])
        Xva = np.where(np.isnan(X[mva]), med, X[mva])
        for nm, ov, mx in CFGS:
            hp = dict(BASE); hp.update(ov)
            m = HistGradientBoostingClassifier(max_iter=a.step, **hp)
            best = (np.inf, 0)
            for n in range(a.step, mx + 1, a.step):
                m.set_params(max_iter=n); m.fit(Xtr, y[mtr])
                vl = log_loss(y[mva], m.predict_proba(Xva)[:, 1])
                if vl < best[0]:
                    best = (vl, n)
            res[nm].append(best); rows.append((nm, fi, best[1], best[0]))
        print(f"  fold {fi} 完成({time.time()-t0:.0f}s)", flush=True)

    print(f"\n特徵 {len(FE)} 欄  母體 {len(R)} 對 / {len(set(sc))} 場"
          f"  每 fold 訓練 3361~3362 場 / 驗證 374 場\n")
    print("| 設定 | " + " | ".join(f"fold{i} 驗證loss" for i in range(5))
          + " | **平均** | 選中棵數 |")
    print("|---" * 8 + "|")
    for nm, _o, _m in CFGS:
        v = [x[0] for x in res[nm]]; n = [x[1] for x in res[nm]]
        print(f"| {nm} | " + " | ".join(f"{x:.4f}" for x in v)
              + f" | **{np.mean(v):.4f}** | {', '.join(map(str, n))} |")
    print("\n| 比較 | 贏 baseline 的 fold 數 | 逐 fold 差值 | 平均差 |")
    print("|---|---|---|---|")
    b = [x[0] for x in res["baseline"]]
    for nm, _o, _m in CFGS:
        if nm == "baseline":
            continue
        d = [res[nm][i][0] - b[i] for i in range(5)]
        print(f"| {nm} vs baseline | **{sum(1 for x in d if x < 0)}/5** | "
              + ", ".join(f"{x:+.4f}" for x in d) + f" | **{np.mean(d):+.4f}** |")
    with open(H / "confirm_gbm_5fold.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["config", "fold", "best_n_trees", "best_val_loss"])
        for r_ in rows:
            w.writerow([r_[0], r_[1], r_[2], f"{r_[3]:.6f}"])
    print(f"\n[存檔] {H/'confirm_gbm_5fold.csv'}  總耗時 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
