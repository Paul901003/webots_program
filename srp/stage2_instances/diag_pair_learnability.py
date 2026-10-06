#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_pair_learnability.py — 階段 A:判斷「相鄰群對該不該合併」這個二元分類問題
是否值得訓練模型(而非繼續手調 SPAN_THR / θ)。

★ 新檔,唯讀,不產生任何 instances root、不跑 CLIP、不跑 GPU。

問題表述:divB 的合併決策 = 對每一對 3D 相鄰群 (X,Y) 輸出「該併 / 不該併」。
現行「模型」是 2 特徵手工規則(merge_div_guard.py:125,128-135):
    該併 ⟺ span_frac > SPAN_THR  AND  NOT(div_X ≥ θ AND div_Y ≥ θ)
本檔問:有沒有更好的決策函數?若沒有,是「特徵不足」還是「資料本身矛盾」?

輸入:
  - diag_nest_signal_<tag>_pairs.csv(由 diag_nest_signal.py 產;含 same_obj 標籤 +
    span_frac/nest_or/nest_dir/cont_med/covis)
  - 另算的免費特徵(occupancy + labels 已存,不需重跑任何上游):
      div_x / div_y / div_min / div_max        ← group_div 原值(現行只用 div≥θ 的布林)
      nvox_x / nvox_y / nvox_ratio            ← 兩群表面 voxel 數
      bnd_njump_deg                            ← ★兩群 3D 交界處的平均法向夾角(度)
                                                  「法向量」真正可能有用的用法,非 div 的純量摘要

四個判準(先講好判讀標準,避免事後找理由):
  1. 貝氏誤差下界:特徵量化後「同格同時有正負類」的配對比例 → 任何模型都分不開的部分
  2. 多特徵 GBM/logistic vs 最佳單特徵的 AUC 提升
       提升 <0.02 → 無交互作用可學,不值得訓練
       提升 ≥0.05 → 有東西可學
  3. ★ 按【場景】切 5-fold(GroupKFold),不可按配對切(同場配對高度相關會高估)
       test 比 train 低 >0.05 → 過擬合、樣本不足
  4. 現行規則(span_frac>0.99)的 FP/FN 在特徵空間是否可分

用法: ./diag_pair_learnability.py [--pairs diag_nest_signal_base_pairs.csv] [--sp-thr 0.99]
env : BASE_ROOT HULL_ROOT_NAME(供算 div / nvox / 法向夾角)
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(HERE))
import merge_div_guard as MD                      # 直接用它的 group_div,不重寫

EVAL = REPO / "data" / "eval"
BASE = os.environ.get("BASE_ROOT", "srp_hull_semcluster_reNNfpSd_am1_stkb")
HULL = os.environ.get("HULL_ROOT_NAME", "srp_hull_mv2_v12_am1")


def scene_feats(sc, pairs, base_root=None):
    """回 {(x,y): dict};算 div / nvox / 交界法向夾角。pairs=該場要算的 (x,y) 清單。
    base_root:該場的語意分群 root 名。預設 None = 用 env BASE_ROOT。
    ★ 2026-10-04 新增:訓練集與測試集可能來自【不同的 semcluster root】
      (例如 stkb 訓練、occb 測試),原本只有單一全域 BASE 會去錯的 root 找檔案。"""
    occ = np.load(EVAL / HULL / sc / "hull.npz")["occupancy"]
    labels = np.load(EVAL / (base_root or BASE) / sc / "instances.npz")["labels"]
    gids = [int(k) for k in np.unique(labels) if k > 0]
    div = MD.group_div(occ, labels, gids)
    g0, g1, g2 = np.gradient(occ.astype(float))
    st = ndimage.generate_binary_structure(3, 3)        # 26 鄰接
    nvox = {g: int((labels == g).sum()) for g in gids}
    out = {}
    cache = {}
    for (x, y) in pairs:
        mx = (labels == x); my = (labels == y)
        # 交界:X 中與 Y 26-鄰接的 voxel,及反向
        bx = mx & ndimage.binary_dilation(my, st)
        by = my & ndimage.binary_dilation(mx, st)
        nj = np.nan
        if bx.sum() >= 5 and by.sum() >= 5:
            def mean_unit(m):
                gr = np.stack([g0[m], g1[m], g2[m]], 1)
                mg = np.linalg.norm(gr, axis=1); k = mg > 1e-6
                if k.sum() < 3: return None
                u = gr[k] / mg[k, None]
                v = u.mean(0); n = np.linalg.norm(v)
                return v / n if n > 1e-9 else None
            ux, uy = mean_unit(bx), mean_unit(by)
            if ux is not None and uy is not None:
                nj = float(np.degrees(np.arccos(np.clip(float(ux @ uy), -1, 1))))
        dx, dy = div.get(x, 0.0), div.get(y, 0.0)
        nx_, ny_ = nvox.get(x, 0), nvox.get(y, 0)
        out[(x, y)] = dict(div_x=dx, div_y=dy, div_min=min(dx, dy), div_max=max(dx, dy),
                           nvox_x=nx_, nvox_y=ny_,
                           nvox_min=min(nx_, ny_), nvox_max=max(nx_, ny_),
                           nvox_ratio=min(nx_, ny_) / max(max(nx_, ny_), 1),
                           bnd_njump_deg=nj)
    return out


def auc(y, s):
    return roc_auc_score(y, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="diag_nest_signal_base_pairs.csv")
    ap.add_argument("--sp-thr", type=float, default=0.99)
    ap.add_argument("--tag", default="base")
    a = ap.parse_args()
    R = list(csv.DictReader(open(HERE / a.pairs)))
    byscene = defaultdict(list)
    for r in R:
        byscene[r["scene"]].append((int(r["gid_x"]), int(r["gid_y"])))
    print(f"[算新特徵] {len(byscene)} 場 / {len(R)} 對 ...", flush=True)
    F = {}
    for i, (sc, ps) in enumerate(sorted(byscene.items())):
        F[sc] = scene_feats(sc, ps)
        if (i + 1) % 60 == 0:
            print(f"    {i+1}/{len(byscene)}", flush=True)
    rows = []
    for r in R:
        k = (int(r["gid_x"]), int(r["gid_y"]))
        d = dict(scene=r["scene"], y=int(r["same_obj"]),
                 span_frac=float(r["span_frac"]), nest_or=float(r["nest_or"]),
                 nest_dir=float(r["nest_dir"]), cont_med=float(r["cont_med"]),
                 covis=float(r["covis"]))
        d.update(F[r["scene"]][k])
        rows.append(d)
    FEATS = ["span_frac", "nest_or", "nest_dir", "cont_med", "covis",
             "div_x", "div_y", "div_min", "div_max",
             "nvox_x", "nvox_y", "nvox_min", "nvox_max", "nvox_ratio", "bnd_njump_deg"]
    X = np.array([[r[f] for f in FEATS] for r in rows], float)
    y = np.array([r["y"] for r in rows])
    grp = np.array([r["scene"] for r in rows])
    n_nan = int(np.isnan(X).sum())
    print(f"\n母體:配對 {len(y)}  正類(該併) {int(y.sum())}  負類(不該併) {int((1-y).sum())}  "
          f"場數 {len(set(grp))}  NaN 格數 {n_nan}(bnd_njump_deg 算不出時)")

    print("\n" + "=" * 86)
    print("## 判準 2a:單特徵 AUC(方向已校正為「越大越該併」)")
    print("| 特徵 | AUC | 正類平均 | 負類平均 |")
    print("|---|---|---|---|")
    single = {}
    for i, f in enumerate(FEATS):
        v = X[:, i].copy()
        m = ~np.isnan(v)
        s = v[m]; yy = y[m]
        a1 = auc(yy, s)
        if a1 < 0.5:
            a1 = 1 - a1; note = "(反向)"
        else:
            note = ""
        single[f] = a1
        print(f"| `{f}`{note} | **{a1:.4f}** | {s[yy==1].mean():.3f} | {s[yy==0].mean():.3f} |")
    best_f = max(single, key=single.get)
    print(f"\n最佳單特徵:`{best_f}`  AUC={single[best_f]:.4f}")

    print("\n" + "=" * 86)
    print("## 判準 1:貝氏誤差下界(特徵量化後同格同時有正負類)")
    print("| 量化精度(每特徵分箱數) | 用到的特徵 | 衝突格數 | 衝突配對數 | 佔比 | 貝氏誤差下界 |")
    print("|---|---|---|---|---|---|")
    for nb in (3, 5, 10, 20):
        for subset, lbl in ((["span_frac"], "僅 span_frac"),
                            (["span_frac", "div_min"], "span_frac+div_min"),
                            (FEATS, "全部 13 個")):
            idx = [FEATS.index(f) for f in subset]
            V = X[:, idx].copy()
            m = ~np.isnan(V).any(1)
            V = V[m]; yy = y[m]
            Q = np.zeros_like(V, dtype=int)
            for j in range(V.shape[1]):
                col = V[:, j]
                qs = np.quantile(col, np.linspace(0, 1, nb + 1)[1:-1]) if nb > 1 else []
                Q[:, j] = np.searchsorted(qs, col)
            keys = [tuple(r) for r in Q]
            cell = defaultdict(lambda: [0, 0])
            for k, t in zip(keys, yy):
                cell[k][int(t)] += 1
            conflict_cells = sum(1 for v in cell.values() if v[0] > 0 and v[1] > 0)
            conflict_pairs = sum(sum(v) for v in cell.values() if v[0] > 0 and v[1] > 0)
            bayes = sum(min(v) for v in cell.values()) / len(yy)
            print(f"| {nb} | {lbl} | {conflict_cells} / {len(cell)} | {conflict_pairs} | "
                  f"{conflict_pairs/len(yy)*100:.1f}% | **{bayes*100:.2f}%** |")

    print("\n" + "=" * 86)
    print("## 判準 3:按【場景】切 5-fold(GroupKFold);判準 2b:多特徵 vs 最佳單特徵")
    Xi = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    gkf = GroupKFold(n_splits=5)
    res = {}
    models = {
        "logistic(全特徵)": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "GBM(全特徵)": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                                              max_depth=4, random_state=0),
        f"GBM(僅 {best_f})": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                                                     max_depth=4, random_state=0),
        "GBM(span_frac+div_min+covis)": lambda: HistGradientBoostingClassifier(max_iter=300,
                                                 learning_rate=0.06, max_depth=4, random_state=0),
    }
    cols = {"logistic(全特徵)": list(range(len(FEATS))),
            "GBM(全特徵)": list(range(len(FEATS))),
            f"GBM(僅 {best_f})": [FEATS.index(best_f)],
            "GBM(span_frac+div_min+covis)": [FEATS.index(f) for f in ("span_frac", "div_min", "covis")]}
    print("| 模型 | train AUC | **test AUC** | train−test | vs 最佳單特徵 |")
    print("|---|---|---|---|---|")
    for nm, mk in models.items():
        c = cols[nm]
        tr, te = [], []
        for trn, tst in gkf.split(Xi, y, groups=grp):
            m = mk(); m.fit(Xi[trn][:, c], y[trn])
            tr.append(auc(y[trn], m.predict_proba(Xi[trn][:, c])[:, 1]))
            te.append(auc(y[tst], m.predict_proba(Xi[tst][:, c])[:, 1]))
        res[nm] = (float(np.mean(tr)), float(np.mean(te)))
        print(f"| {nm} | {np.mean(tr):.4f} | **{np.mean(te):.4f}** | {np.mean(tr)-np.mean(te):+.4f} | "
              f"{np.mean(te)-single[best_f]:+.4f} |")
    # 對照:按配對隨機切(會高估多少)
    from sklearn.model_selection import KFold
    kf = KFold(5, shuffle=True, random_state=0)
    te2 = []
    for trn, tst in kf.split(Xi):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=4, random_state=0)
        m.fit(Xi[trn], y[trn]); te2.append(auc(y[tst], m.predict_proba(Xi[tst])[:, 1]))
    print(f"\n⚠ 對照:同一個 GBM 若【按配對隨機切】test AUC = {np.mean(te2):.4f} "
          f"(按場景切是 {res['GBM(全特徵)'][1]:.4f},高估 {np.mean(te2)-res['GBM(全特徵)'][1]:+.4f})")

    print("\n" + "=" * 86)
    print("## GBM 特徵重要度(permutation importance,按場景切的 held-out)")
    from sklearn.inspection import permutation_importance
    trn, tst = next(iter(gkf.split(Xi, y, groups=grp)))
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=4, random_state=0)
    m.fit(Xi[trn], y[trn])
    pi = permutation_importance(m, Xi[tst], y[tst], n_repeats=10, random_state=0, scoring="roc_auc")
    print("| 特徵 | AUC 下降(mean) | std |")
    print("|---|---|---|")
    for i in np.argsort(-pi.importances_mean):
        print(f"| `{FEATS[i]}` | {pi.importances_mean[i]:+.4f} | {pi.importances_std[i]:.4f} |")

    print("\n" + "=" * 86)
    print("## ★ 洩漏檢查:gid 編號順序是否偷帶群大小資訊")
    nlo = X[:, FEATS.index("nvox_x")]; nhi = X[:, FEATS.index("nvox_y")]
    print(f"  配對鍵 (min(gid), max(gid)):低 gid 群 voxel 平均 {nlo.mean():.0f} 中位 {np.median(nlo):.0f}")
    print(f"                              高 gid 群 voxel 平均 {nhi.mean():.0f} 中位 {np.median(nhi):.0f}")
    print(f"  低 gid 群比高 gid 群大的比例 = {(nlo>nhi).mean()*100:.1f}%")
    print(f"  → gid 編號與群大小相關(semcluster 的 instance 編號依 big 元件迴圈順序給,大群傾向小編號)")
    print(f"  → 所以必須比對「順序不變特徵集」才能排除洩漏\n")
    SETS = {
        "A 全部(含 x/y,可能洩漏)": FEATS,
        "B 順序不變(min/max/ratio)": ["span_frac", "nest_or", "nest_dir", "cont_med", "covis",
                                       "div_min", "div_max", "nvox_min", "nvox_max", "nvox_ratio",
                                       "bnd_njump_deg"],
        "C 順序不變且去掉群大小": ["span_frac", "nest_or", "nest_dir", "cont_med", "covis",
                                   "div_min", "div_max", "bnd_njump_deg"],
        "E 現行 2 旋鈕(span_frac + div 連續值)": ["span_frac", "div_min", "div_max"],
        "D 只有 span_frac(現行主訊號)": ["span_frac"],
    }
    aucs = {}
    for nm, fs in SETS.items():
        c = [FEATS.index(f) for f in fs]
        tr, te = [], []
        for trn, tst in GroupKFold(5).split(Xi, y, groups=grp):
            mm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                                max_depth=4, random_state=0)
            mm.fit(Xi[trn][:, c], y[trn])
            tr.append(auc(y[trn], mm.predict_proba(Xi[trn][:, c])[:, 1]))
            te.append(auc(y[tst], mm.predict_proba(Xi[tst][:, c])[:, 1]))
        aucs[nm] = (float(np.mean(tr)), float(np.mean(te)), len(fs))
    d = aucs["D 只有 span_frac(現行主訊號)"][1]
    print("| 特徵集 | 特徵數 | train AUC | **test AUC** | train−test | vs 只有 span_frac |")
    print("|---|---|---|---|---|---|")
    for nm in ("A 全部(含 x/y,可能洩漏)", "B 順序不變(min/max/ratio)",
               "C 順序不變且去掉群大小", "E 現行 2 旋鈕(span_frac + div 連續值)",
               "D 只有 span_frac(現行主訊號)"):
        t_, e_, n_ = aucs[nm]
        delta = "—" if nm.startswith("D") else f"{e_-d:+.4f}"
        print(f"| {nm} | {n_} | {t_:.4f} | **{e_:.4f}** | {t_-e_:+.4f} | {delta} |")
    print(f"\n  A({aucs['A 全部(含 x/y,可能洩漏)'][1]:.4f}) vs B({aucs['B 順序不變(min/max/ratio)'][1]:.4f}) "
          f"差 {aucs['B 順序不變(min/max/ratio)'][1]-aucs['A 全部(含 x/y,可能洩漏)'][1]:+.4f}"
          f" → 洩漏{'可忽略' if abs(aucs['B 順序不變(min/max/ratio)'][1]-aucs['A 全部(含 x/y,可能洩漏)'][1])<0.01 else '不可忽略'}")

    print("\n" + "=" * 86)
    print(f"## 判準 4:現行規則(span_frac > {a.sp_thr})的錯誤在特徵空間是否可分")
    sf = X[:, FEATS.index("span_frac")]
    pred = sf > a.sp_thr
    FP = pred & (y == 0); FN = (~pred) & (y == 1); TP = pred & (y == 1); TN = (~pred) & (y == 0)
    print(f"TP={TP.sum()}  FP={FP.sum()}  FN={FN.sum()}  TN={TN.sum()}  "
          f"precision={TP.sum()/max(pred.sum(),1):.4f}  recall={TP.sum()/max(y.sum(),1):.4f}")
    print("\n### 四類在各特徵上的平均(看 FP 能否與 TP 區分、FN 能否與 TN 區分)")
    print("| 特徵 | TP(對) | FP(誤併) | FN(漏併) | TN(對) | FP vs TP 可分? |")
    print("|---|---|---|---|---|---|")
    for i, f in enumerate(FEATS):
        v = X[:, i]
        def mn(mask):
            w = v[mask]; w = w[~np.isnan(w)]
            return np.mean(w) if len(w) else np.nan
        tp_, fp_, fn_, tn_ = mn(TP), mn(FP), mn(FN), mn(TN)
        # FP vs TP 的單特徵 AUC(只在 pred=True 的子集上)
        sub = pred & ~np.isnan(v)
        sep = "—"
        if sub.sum() > 10 and len(set(y[sub])) == 2:
            A = auc(y[sub], v[sub]); A = max(A, 1 - A)
            sep = f"AUC={A:.3f}"
        print(f"| `{f}` | {tp_:.3f} | {fp_:.3f} | {fn_:.3f} | {tn_:.3f} | {sep} |")
    print("\n### GBM 只在 pred=True 的子集上,能否把 136 個 FP 分出來")
    sub = np.where(pred)[0]
    gsub = grp[sub]
    tr2, te3 = [], []
    for trn, tst in GroupKFold(5).split(Xi[sub], y[sub], groups=gsub):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=4, random_state=0)
        m.fit(Xi[sub][trn], y[sub][trn])
        tr2.append(auc(y[sub][trn], m.predict_proba(Xi[sub][trn])[:, 1]))
        te3.append(auc(y[sub][tst], m.predict_proba(Xi[sub][tst])[:, 1]))
    print(f"  子集 n={len(sub)}(正 {int(y[sub].sum())} / 負 {int((1-y[sub]).sum())})  "
          f"train AUC={np.mean(tr2):.4f}  **test AUC={np.mean(te3):.4f}**")
    print(f"  (0.5 = 完全分不出來;>0.7 = 有救)")


if __name__ == "__main__":
    main()
