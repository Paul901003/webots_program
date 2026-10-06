#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gbm_pair_score_heldout.py — 階段 B 的乾淨驗證:294 場訓練 → 1268 場完全未用過的 held-out。

★ 新檔。由 gbm_pair_score.py 改寫(不是 OOF,而是單一模型:全部 294 場訓練、預測 1268 場)。

為什麼需要這支:gbm_pair_score.py 的 OOF 機率在【場景層級】無洩漏,但
  **特徵集與超參數是在同一批 294 場上挑的**(階段 A 的四判準、A/B 特徵集比較都在 294 場上做),
  屬輕微選擇偏差。stkb 全量 1562 場裡有 1268 場從頭到尾沒被碰過 → 現成的乾淨測試集。

訓練:294 場的全部 2171 對(不切 fold,直接全拿來訓)
測試:1268 場的所有相鄰對(由 diag_nest_signal.py 以同一支程式產出)
特徵:與 gbm_pair_score.py 完全相同的 11 個「順序不變」特徵
超參數:完全相同(max_iter=300, learning_rate=0.06, max_depth=4, random_state=0)

一致性檢查(內建,不過就 raise):
  - 訓練場與測試場交集必須為 0
  - 測試集每一對都要有機率
  - 訓練集自身的 AUC 必須 ≈1.0(過擬合訓練集是正常的,但若明顯不到就是特徵/標籤出錯)

輸出:pair_score_gbm_heldout.csv(scene, gid_x, gid_y, same_obj, prob)
用法: ./gbm_pair_score_heldout.py [--train-pairs ...] [--test-pairs ...] [--out ...]
env : BASE_ROOT HULL_ROOT_NAME
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(HERE))
import diag_pair_learnability as DL      # 用它的 scene_feats,不重寫

FEATS_B = ["span_frac", "nest_or", "nest_dir", "cont_med", "covis",
           "div_min", "div_max", "nvox_min", "nvox_max", "nvox_ratio", "bnd_njump_deg"]


def build(pairs_csv, base_root=None):
    """base_root:該批配對所屬場景的語意分群 root 名(None = env BASE_ROOT)。
    ★ 2026-10-04:訓練集與測試集可來自不同 root(stkb 訓練 / occb·nb 測試)。"""
    R = list(csv.DictReader(open(HERE / pairs_csv)))
    bys = defaultdict(list)
    for r in R:
        bys[r["scene"]].append((int(r["gid_x"]), int(r["gid_y"])))
    print(f"  [{pairs_csv}] {len(bys)} 場 / {len(R)} 對,算 3D 特徵 ...", flush=True)
    F = {}
    for i, (sc, ps) in enumerate(sorted(bys.items())):
        F[sc] = DL.scene_feats(sc, ps, base_root=base_root)
        if (i + 1) % 200 == 0:
            print(f"      {i+1}/{len(bys)}", flush=True)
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
    y = np.array([r["y"] for r in rows])
    return rows, X, y, nan_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pairs", default="diag_nest_signal_base_pairs.csv")
    ap.add_argument("--test-pairs", default="diag_nest_signal_heldout_pairs.csv")
    ap.add_argument("--out", default="pair_score_gbm_heldout.csv")
    ap.add_argument("--train-base-root", default=None,
                    help="訓練配對所屬場景的語意分群 root(預設用 env BASE_ROOT)")
    ap.add_argument("--test-base-root", default=None,
                    help="測試配對所屬場景的語意分群 root(預設用 env BASE_ROOT)")
    a = ap.parse_args()
    print(f"[訓練集] base_root={a.train_base_root or DL.BASE}")
    rtr, Xtr, ytr, ntr = build(a.train_pairs, a.train_base_root)
    print(f"[測試集] base_root={a.test_base_root or DL.BASE}")
    rte, Xte, yte, nte = build(a.test_pairs, a.test_base_root)
    # NaN 用【訓練集】的中位數填補(不可用測試集統計,那是洩漏)
    med = np.nanmedian(Xtr, axis=0)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    str_ = set(r["scene"] for r in rtr); ste = set(r["scene"] for r in rte)
    inter = str_ & ste
    if inter:
        raise ValueError(f"訓練場與測試場有 {len(inter)} 場重疊,例:{sorted(inter)[:3]}")
    print(f"\n訓練:{len(ytr)} 對 / {len(str_)} 場  正類 {int(ytr.sum())} 負類 {int((1-ytr).sum())}  NaN {ntr} 格")
    print(f"測試:{len(yte)} 對 / {len(ste)} 場  正類 {int(yte.sum())} 負類 {int((1-yte).sum())}  NaN {nte} 格")
    print(f"場景交集 = 0 ✓   NaN 以【訓練集】中位數填補(不用測試集統計)")

    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                       max_depth=4, random_state=0)
    m.fit(Xtr, ytr)
    ptr = m.predict_proba(Xtr)[:, 1]
    pte = m.predict_proba(Xte)[:, 1]
    atr = roc_auc_score(ytr, ptr); ate = roc_auc_score(yte, pte)
    print(f"\n訓練集 AUC = {atr:.4f}   **held-out AUC = {ate:.4f}**   差 {atr-ate:+.4f}")
    print(f"  對照:同特徵集的 OOF AUC(294 場內)= 0.9740")
    if atr < 0.99:
        raise ValueError(f"訓練集 AUC {atr:.4f} < 0.99,特徵或標籤可能有問題")
    if np.isnan(pte).any():
        raise ValueError("測試集有對沒拿到機率")
    print("  ✓ 一致性檢查通過")

    print("\n## held-out 上各機率門檻的 precision / recall")
    print("| 門檻 P | 判該併 | TP | FP | precision | recall |")
    print("|---|---|---|---|---|---|")
    for P in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        s = pte > P
        tp = int((s & (yte == 1)).sum()); fp = int((s & (yte == 0)).sum())
        print(f"| >{P} | {int(s.sum())} | {tp} | {fp} | {tp/max(s.sum(),1):.4f} | {tp/yte.sum():.4f} |")
    print("\n## 對照:held-out 上 span_frac>0.99 的 precision / recall")
    sf = Xte[:, FEATS_B.index("span_frac")]
    s = sf > 0.99
    tp = int((s & (yte == 1)).sum()); fp = int((s & (yte == 0)).sum())
    print(f"  span_frac>0.99: 判該併 {int(s.sum())}  TP {tp}  FP {fp}  "
          f"precision {tp/max(s.sum(),1):.4f}  recall {tp/yte.sum():.4f}")
    print(f"  span_frac 單特徵 held-out AUC = {max(roc_auc_score(yte,sf),1-roc_auc_score(yte,sf)):.4f}")

    out = HERE / a.out
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scene", "gid_x", "gid_y", "same_obj", "prob"])
        for r, p_ in zip(rte, pte):
            w.writerow([r["scene"], r["gid_x"], r["gid_y"], r["y"], f"{p_:.6f}"])
    print(f"\n[存檔] {out.name}({len(rte)} 對)")


if __name__ == "__main__":
    main()
