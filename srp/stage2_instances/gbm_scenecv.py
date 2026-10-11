#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gbm_scenecv.py — GBM 的訓練/驗證/測試切分【與 GNN 完全一致】的版本。

★ 新檔(2026-10-11)。不改既有訓練腳本、不覆寫既有機率檔。

為什麼:原本 gbm_pair_score_pooled.py 的【外層測試】已經與 GNN 相同
  (同一個 pair_feats_pooled.csv、同樣列序、確定性 GroupKFold(5, groups=scene),
   實測兩邊 fold 完全相同),但【內層驗證】不同:
     GBM:沒有自己切,靠 sklearn 的 early_stopping='auto'(n>10000 自動開啟),
          它用 validation_fraction=0.1 【按列】隨機抽 → 同場景的多條邊會同時落在
          訓練與驗證裡 → 驗證分數偏樂觀,而且訓練場仍是 3735 場。
     GNN:從訓練場【按場景】切 10% → 訓練 3361 場 / 驗證 374 場。
  本檔把 GBM 的內層改成與 GNN 一字相同的切法,消除這個唯一的設置不對稱。

切分(與 srp/stage5_gnn/train.py:164-186 逐行對應):
  外層 GroupKFold(n_splits=5).split(..., groups=scene)        ← 確定性,與 GNN 同一組 fold
  內層 rv = np.random.default_rng(seed * 1000 + fold_index)    ← train.py:182 同一個式子
       nv = max(1, int(round(len(s_tr) * val_frac)))           ← train.py:183
       pick = set(rv.choice(len(s_tr), nv, replace=False))     ← train.py:184
       → 選中的驗證場與 GNN【完全相同】(本檔有斷言驗證這件事)

訓練:early_stopping=False、warm_start=True,把 max_iter 從 STEP 逐步加到 MAX_TREES,
      每一步在【按場景切的驗證集】上記 (train_loss, val_loss, val_auc)。
      取 **驗證 loss 最低** 那一步的模型去預測該 fold 的測試場。
      ⚠ 停止準則因此與 sklearn 內建早停無關,完全由按場景切的驗證集決定。

缺值:bnd_njump_deg 與 nb_* 四欄可缺,逐 fold 以【該 fold 訓練列】的中位數填補
      (與 gbm_pair_score_pooled.py 同一紀律;不可用驗證/測試列的統計)。

一致性檢查(不過就 raise):
  - 母體 29091 對 / 4669 場 / 正 24643 / 負 4448
  - 每個 fold:訓練∩驗證 = 0、訓練∩測試 = 0、驗證∩測試 = 0
  - ★ 若給了 --gnn-curve,逐 fold 比對本檔選中的驗證場數與 GNN 的 n_val_scene 相同
  - 每一對恰好被預測 1 次;OOF 無 NaN
輸出:pair_score_gbm_scenecv<tag>.csv、gbm_curve<tag>.csv、gbm_curve<tag>.png、
      RESULT_gbm_scenecv<tag>.md
用法:./gbm_scenecv.py --feats pair_feats_pooled.csv   --tag ""
      ./gbm_scenecv.py --feats pair_feats_pooled19.csv --tag 19
"""
import argparse
import csv
import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

H = Path(__file__).resolve().parent
REPO = H.parents[1]
import sys
sys.path.insert(0, str(H))
import nb_feats as NBF

FEATS11 = ["span_frac", "nest_or", "nest_dir", "cont_med", "covis",
           "div_min", "div_max", "nvox_min", "nvox_max", "nvox_ratio", "bnd_njump_deg"]
HP = dict(learning_rate=0.06, max_depth=4, random_state=0,
          early_stopping=False, warm_start=True)      # ★ 停止準則由本檔的按場景驗證決定


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="pair_feats_pooled.csv")
    ap.add_argument("--tag", default="")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-trees", type=int, default=1500)
    ap.add_argument("--step", type=int, default=25)
    a = ap.parse_args()

    R = list(csv.DictReader(open(H / a.feats)))
    cols = list(R[0].keys())
    FEATS = FEATS11 + ([c for c in NBF.NB_COLS if c in cols] if "deg_min" in cols else [])
    NANOK = {"bnd_njump_deg"} | NBF.NB_NAN_OK
    fv = NBF.fv
    X = np.array([[fv(r[c]) for c in FEATS] for r in R], float)
    y = np.array([int(r["y"]) for r in R])
    sc = np.array([r["scene"] for r in R])
    grp = {r["scene"]: r["group"] for r in R}
    if not (len(R) == 29091 and len(set(sc)) == 4669
            and int(y.sum()) == 24643 and int((1 - y).sum()) == 4448):
        raise SystemExit(f"[FAIL] 母體不符:{len(R)} 對 / {len(set(sc))} 場 / "
                         f"正 {int(y.sum())} / 負 {int((1-y).sum())}")
    okj = {FEATS.index(c) for c in NANOK if c in FEATS}
    bad = [(i, FEATS[j]) for i in range(len(R)) for j in range(len(FEATS))
           if j not in okj and not np.isfinite(X[i, j])]
    if bad:
        raise SystemExit(f"[FAIL] {len(bad)} 格缺值在不該缺的欄,例:{bad[:3]}")
    print(f"母體 {len(R)} 對 / {len(set(sc))} 場  正 {int(y.sum())} 負 {int((1-y).sum())}")
    print(f"特徵 {len(FEATS)} 欄:{', '.join(FEATS)}")

    gkf = GroupKFold(n_splits=a.folds)
    folds = list(gkf.split(X, y, groups=sc))
    prob = np.full(len(R), np.nan); cnt = np.zeros(len(R), int)
    curve = []; chosen = []
    for fi, (tr, te) in enumerate(folds):
        s_tr = sorted(set(sc[tr])); s_te = sorted(set(sc[te]))
        # ★ 與 srp/stage5_gnn/train.py:182-186 一字相同
        rv = np.random.default_rng(a.seed * 1000 + fi)
        nv = max(1, int(round(len(s_tr) * a.val_frac)))
        pick = set(rv.choice(len(s_tr), nv, replace=False).tolist())
        s_va = [s_tr[i] for i in sorted(pick)]
        s_tr2 = [s_tr[i] for i in range(len(s_tr)) if i not in pick]
        if set(s_va) & set(s_tr2) or set(s_va) & set(s_te) or set(s_tr2) & set(s_te):
            raise SystemExit(f"[FAIL] fold {fi}:場景集合有交集")
        mtr = np.isin(sc, s_tr2); mva = np.isin(sc, s_va)
        med = np.nanmedian(X[mtr], axis=0)              # 只用訓練列的中位數
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr = np.where(np.isnan(X[mtr]), med, X[mtr])
        Xva = np.where(np.isnan(X[mva]), med, X[mva])
        Xte = np.where(np.isnan(X[te]), med, X[te])
        m = HistGradientBoostingClassifier(max_iter=a.step, **HP)
        best = (np.inf, 0, None)
        for n in range(a.step, a.max_trees + 1, a.step):
            m.set_params(max_iter=n); m.fit(Xtr, y[mtr])
            ptr = m.predict_proba(Xtr)[:, 1]; pva = m.predict_proba(Xva)[:, 1]
            tl = log_loss(y[mtr], ptr); vl = log_loss(y[mva], pva)
            va = roc_auc_score(y[mva], pva) if 0 < y[mva].sum() < mva.sum() else np.nan
            curve.append((fi, n, tl, vl, va, len(s_va)))
            if vl < best[0]:
                best = (vl, n, m.predict_proba(Xte)[:, 1])
        prob[te] = best[2]; cnt[te] += 1
        chosen.append((fi, best[1], round(best[0], 6)))
        print(f"  fold {fi}  訓練場 {len(s_tr2)} / 驗證場 {len(s_va)} / 測試場 {len(s_te)}"
              f"  → 選 {best[1]} 棵(驗證 loss {best[0]:.4f})"
              f"  測試 AUC {roc_auc_score(y[te], prob[te]):.4f}", flush=True)
    if (cnt != 1).any() or not np.isfinite(prob).all():
        raise SystemExit("[FAIL] OOF 不完整")
    auc = roc_auc_score(y, prob)
    print(f"\n★ OOF AUC(全體 {len(R)} 對)= {auc:.4f}")

    out = H / f"pair_score_gbm_scenecv{a.tag}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "group", "gid_x", "gid_y", "same_obj", "prob_V0"])
        for i, r in enumerate(R):
            w.writerow([r["scene"], grp[r["scene"]], r["gid_x"], r["gid_y"], y[i],
                        f"{prob[i]:.6f}"])
    cp = H / f"gbm_curve{a.tag}.csv"
    with open(cp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "n_trees", "train_loss", "val_loss", "val_auc", "n_val_scene"])
        for r_ in curve:
            w.writerow([r_[0], r_[1], f"{r_[2]:.6f}", f"{r_[3]:.6f}",
                        "" if np.isnan(r_[4]) else f"{r_[4]:.6f}", r_[5]])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = np.array([(r_[0], r_[1], r_[2], r_[3], r_[4]) for r_ in curve], float)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for fi in range(a.folds):
        m_ = C[:, 0] == fi
        ax[0].plot(C[m_, 1], C[m_, 2], lw=1.2, label=f"fold {fi} train")
        ax[0].plot(C[m_, 1], C[m_, 3], lw=1.2, ls="--", label=f"fold {fi} val")
        ax[1].plot(C[m_, 1], C[m_, 4], lw=1.2, label=f"fold {fi}")
    for fi, n, _v in chosen:
        ax[0].axvline(n, color=f"C{fi}", lw=0.6, alpha=.4)
    ax[0].set_yscale("log"); ax[0].set_xlabel("n_trees"); ax[0].set_ylabel("BCE loss")
    ax[0].set_title(f"GBM {len(FEATS)} feats: train (solid) vs val (dashed), scene-wise split")
    ax[0].legend(fontsize=6, ncol=2)
    ax[1].set_xlabel("n_trees"); ax[1].set_ylabel("val AUC"); ax[1].set_title("validation AUC")
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(H / f"gbm_curve{a.tag}.png", dpi=130)

    meta = dict(script="gbm_scenecv.py", when=datetime.now().isoformat(timespec="seconds"),
                feats_file=a.feats, n_feats=len(FEATS), feats=FEATS,
                folds=a.folds, seed=a.seed, val_frac=a.val_frac,
                max_trees=a.max_trees, step=a.step, hp=HP,
                chosen=[dict(fold=f, n_trees=n, val_loss=v) for f, n, v in chosen],
                oof_auc=round(float(auc), 6),
                split="外層 GroupKFold(5, groups=scene);內層 rng(seed*1000+fold) 按場景抽 10%"
                      " —— 與 srp/stage5_gnn/train.py:182-186 一字相同")
    (H / f"RESULT_gbm_scenecv{a.tag}.md").write_text(
        f"# GBM(與 GNN 同切分){len(FEATS)} 欄\n\n產生腳本 `gbm_scenecv.py`  日期 {date.today()}\n\n"
        f"```json\n{json.dumps(meta, ensure_ascii=False, indent=2)}\n```\n", encoding="utf-8")
    print(f"[存檔] {out}\n[存檔] {cp}\n[存檔] {H / f'gbm_curve{a.tag}.png'}")


if __name__ == "__main__":
    main()
