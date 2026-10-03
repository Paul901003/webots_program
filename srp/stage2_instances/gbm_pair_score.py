#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gbm_pair_score.py — 階段 B-1:產「相鄰群對該不該合併」的 out-of-fold 機率。

★ 新檔,唯讀輸入、只寫一個 CSV。不產生任何 instances root。

為什麼用 out-of-fold:每一對的機率都由「**沒看過它所在場景**」的模型預測
(GroupKFold 按場景切 5-fold)→ 294 場全部可用於端到端評估且無洩漏,
不必犧牲 20% 場景當 held-out。

特徵集 = 階段 A 的「B 順序不變」11 特徵(不含 div_x/div_y/nvox_x/nvox_y,
避免依賴 gid 編號順序;階段 A 已驗證 A vs B 只差 -0.0019,洩漏可忽略)。
特徵與標籤來源、計算程式與階段 A 完全相同(`diag_pair_learnability.scene_feats` 複製)。

一致性檢查(內建,不過就 raise):
  - 每一對都要有機率
  - 重算 OOF AUC 必須與階段 A 的 test AUC 相符(容差 0.005)

輸出:pair_score_gbm_oof.csv(scene, gid_x, gid_y, same_obj, prob, fold)
用法: ./gbm_pair_score.py [--pairs diag_nest_signal_base_pairs.csv] [--out pair_score_gbm_oof.csv]
env : BASE_ROOT HULL_ROOT_NAME
"""
import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(HERE))
import diag_pair_learnability as DL      # 用它的 scene_feats,不重寫

FEATS_B = ["span_frac", "nest_or", "nest_dir", "cont_med", "covis",
           "div_min", "div_max", "nvox_min", "nvox_max", "nvox_ratio", "bnd_njump_deg"]
EXPECT_AUC = 0.9740        # 階段 A 的「B 順序不變」test AUC
TOL = 0.005


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="diag_nest_signal_base_pairs.csv")
    ap.add_argument("--out", default="pair_score_gbm_oof.csv")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    R = list(csv.DictReader(open(HERE / a.pairs)))
    byscene = defaultdict(list)
    for r in R:
        byscene[r["scene"]].append((int(r["gid_x"]), int(r["gid_y"])))
    print(f"[算特徵] {len(byscene)} 場 / {len(R)} 對 ...", flush=True)
    F = {}
    for i, (sc, ps) in enumerate(sorted(byscene.items())):
        F[sc] = DL.scene_feats(sc, ps)
        if (i + 1) % 60 == 0:
            print(f"    {i+1}/{len(byscene)}", flush=True)
    rows = []
    for r in R:
        k = (int(r["gid_x"]), int(r["gid_y"]))
        d = dict(scene=r["scene"], gid_x=k[0], gid_y=k[1], y=int(r["same_obj"]),
                 span_frac=float(r["span_frac"]), nest_or=float(r["nest_or"]),
                 nest_dir=float(r["nest_dir"]), cont_med=float(r["cont_med"]),
                 covis=float(r["covis"]))
        d.update(F[r["scene"]][k])
        rows.append(d)
    X = np.array([[r[f] for f in FEATS_B] for r in rows], float)
    nan_n = int(np.isnan(X).sum())
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    y = np.array([r["y"] for r in rows])
    grp = np.array([r["scene"] for r in rows])
    print(f"\n配對 {len(y)}  正類 {int(y.sum())}  負類 {int((1-y).sum())}  場數 {len(set(grp))}  "
          f"NaN 填補 {nan_n} 格  特徵 {len(FEATS_B)} 個(順序不變集)")

    prob = np.full(len(y), np.nan)
    fold = np.full(len(y), -1, int)
    for fi, (trn, tst) in enumerate(GroupKFold(a.folds).split(X, y, groups=grp)):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                           max_depth=4, random_state=0)
        m.fit(X[trn], y[trn])
        prob[tst] = m.predict_proba(X[tst])[:, 1]
        fold[tst] = fi
        print(f"  fold {fi}: train {len(trn)} 對 / {len(set(grp[trn]))} 場  "
              f"test {len(tst)} 對 / {len(set(grp[tst]))} 場  "
              f"test AUC={roc_auc_score(y[tst], prob[tst]):.4f}")

    # ★ 一致性檢查
    if np.isnan(prob).any():
        raise ValueError(f"有 {int(np.isnan(prob).sum())} 對沒拿到機率")
    if (fold < 0).any():
        raise ValueError("有對沒被指派 fold")
    for sc in set(grp):
        fs = set(fold[grp == sc].tolist())
        if len(fs) != 1:
            raise ValueError(f"場景 {sc} 的配對落在多個 fold:{fs}(GroupKFold 應保證同場同 fold)")
    oof = roc_auc_score(y, prob)
    print(f"\nOOF AUC(全部 {len(y)} 對)= {oof:.4f}   階段 A 的 B 集 test AUC = {EXPECT_AUC:.4f}   "
          f"差 {oof-EXPECT_AUC:+.4f}")
    if abs(oof - EXPECT_AUC) > TOL:
        raise ValueError(f"OOF AUC {oof:.4f} 與階段 A 的 {EXPECT_AUC:.4f} 差超過容差 {TOL}"
                         f" → 特徵或切分不一致,不可往下用")
    print("  ✓ 一致性檢查全部通過")

    out = HERE / a.out
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "gid_x", "gid_y", "same_obj", "prob", "fold"])
        for r, p_, f_ in zip(rows, prob, fold):
            w.writerow([r["scene"], r["gid_x"], r["gid_y"], r["y"], f"{p_:.6f}", f_])
    print(f"\n[存檔] {out.name}")
    print("\n機率分佈(正類 vs 負類):")
    print("| 機率區間 | 該併(正) | 不該併(負) | 該區間 precision |")
    print("|---|---|---|---|")
    for lo, hi in ((0,0.1),(0.1,0.3),(0.3,0.5),(0.5,0.7),(0.7,0.9),(0.9,1.01)):
        m = (prob >= lo) & (prob < hi)
        if not m.any():
            print(f"| [{lo:g}, {hi:g}) | 0 | 0 | — |"); continue
        tp = int(y[m].sum())
        print(f"| [{lo:g}, {hi:g}) | {tp} | {int(m.sum())-tp} | {tp/m.sum():.4f} |")
    print("\n各機率門檻的 precision / recall(對照 span_frac>0.99 的 0.9079 / 0.9578):")
    print("| 門檻 P | 判該併 | TP | FP | precision | recall |")
    print("|---|---|---|---|---|---|")
    for P in (0.3,0.4,0.5,0.6,0.7,0.8,0.9):
        s = prob > P
        tp = int((s & (y==1)).sum()); fp = int((s & (y==0)).sum())
        print(f"| >{P} | {int(s.sum())} | {tp} | {fp} | {tp/max(s.sum(),1):.4f} | {tp/y.sum():.4f} |")


if __name__ == "__main__":
    main()
