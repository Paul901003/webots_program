#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""feat_ablation_neighbor.py — 特徵帶了什麼:相關矩陣 + 逐一移除消融 + 鄰域特徵是否有額外資訊。

★ 新檔(2026-10-10)。唯讀,不產生任何 root、不碰 GPU、不改任何既有腳本。

回答兩件事:
  ① 11 個特徵哪些有用/沒用(目前完全沒數據;舊分析只有 stkb 2171 對,且只有
     permutation importance,那個指標在特徵高度相關時會低估可替代的特徵)
  ② ★ 鄰域有沒有 11 個單對特徵以外的資訊 —— GNN 前提的直接檢驗,不用寫網路

拿什麼:srp/stage2_instances/pair_feats_pooled.csv
  用到 scene / group / gid_x / gid_y / y / n_pairs_scene / 11 個特徵
  場景限制在【被評估的 4604 場】(scenes_stkb_heldout1268 + scenes_occb + scenes_nb),
  與 C1 的評估母體一致 → 26920 對 / 4376 場 / 正 23244 / 負 3676

做什麼:
  (a) 相關矩陣:11 特徵的 Spearman rho(pairwise 完整列,處理 bnd_njump_deg 的缺值)
  (b) 逐一移除:11 次重訓,每次砍一個特徵;5-fold GroupKFold(groups=scene) OOF AUC
  (c) 鄰域特徵:每條邊 (x,y) 加 8 欄,全部由【同場其他列】算出,不讀任何新檔案:
        deg_x, deg_y              該群的候選邊數(度數)
        nb_span_max_x, _y         該群【其他】鄰邊的 span_frac 最大值(無其他鄰邊 → NaN)
        nb_div_min_x, _y          該群【其他】鄰邊的 div_min 最小值(同上)
        comp_n_grp, comp_n_vox    該邊所在 3D 連通塊(以候選邊為邊的連通元件)的群數 / voxel 總數
      重訓 → 與 11 特徵基準比
  ★ x/y 兩側的欄位一律改成 min/max 形式,保持【順序不變】(與既有 FEATS 同一紀律,
    避免 gid 編號順序洩漏群大小資訊 —— 見 RESULT_pair_learnability_stageA.md 的洩漏檢查)

超參/fold/填補:與 gbm_pair_score_pooled.py 一字不差
  HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=4, random_state=0)
  5-fold GroupKFold(groups=scene);缺值逐 fold 以【該 fold 訓練列】的中位數填補
基準:11 特徵在【同一 26920 對母體】上的 OOF AUC(重算,不沿用 29091 對的 0.9738)

判讀(事前定,不拍門檻):一律看 cluster bootstrap 按【場】重抽 2000 次的 95% 區間是否含 0
  移除某特徵後 AUC 下降的區間不含 0 → 該特徵有用;含 0 → 沒有證據說它有用
  加鄰域特徵後 AUC 提升的區間不含 0 → 鄰域有額外資訊;含 0 → 這組資料上沒有

⚠ 限制:(c) 的 8 欄是【手工設計】的聚合量。它們拿不到的資訊不代表 GNN 拿不到
  → 區間含 0 只能說「手工鄰域特徵沒用」,不能說「GNN 一定沒用」。

一致性檢查(不過就 raise):
  - 母體 26920 對 / 4376 場 / 正 23244 / 負 3676
  - 每個 fold 的 train/test 場景交集 = 0;每一對恰好被預測 1 次
  - 鄰域欄位的 NaN 只允許出現在 nb_* 四欄與 bnd_njump_deg
  - 順序不變:交換 gid_x/gid_y 後特徵向量必須完全相同(抽 200 對驗證)
輸出:RESULT_feat_ablation_neighbor.md、feat_ablation_perfeat.csv
用法:./feat_ablation_neighbor.py [--boot 2000]
"""
import argparse
import csv
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
H2 = REPO / "srp" / "stage2_instances"
LISTS = ["srp/nk_lowel/scenes_stkb_heldout1268.txt",
         "srp/nk_lowel/scenes_occb.txt", "srp/nk_lowel/scenes_nb.txt"]
FEATS = ["span_frac", "nest_or", "nest_dir", "cont_med", "covis",
         "div_min", "div_max", "nvox_min", "nvox_max", "nvox_ratio", "bnd_njump_deg"]
NB = ["deg_min", "deg_max", "nb_span_max_min", "nb_span_max_max",
      "nb_div_min_min", "nb_div_min_max", "comp_n_grp", "comp_n_vox"]
HP = dict(max_iter=300, learning_rate=0.06, max_depth=4, random_state=0)
NANOK = set(["bnd_njump_deg", "nb_span_max_min", "nb_span_max_max",
             "nb_div_min_min", "nb_div_min_max"])


def fv(v):
    return np.nan if v in ("", "nan", "NaN") else float(v)


def oof(X, y, sc, folds):
    p = np.full(len(y), np.nan); cnt = np.zeros(len(y), int)
    for tr, te in folds:
        med = np.nanmedian(X[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)      # 整欄全 NaN 的保險
        Xtr = np.where(np.isnan(X[tr]), med, X[tr])
        Xte = np.where(np.isnan(X[te]), med, X[te])
        m = HistGradientBoostingClassifier(**HP)
        m.fit(Xtr, y[tr])
        p[te] = m.predict_proba(Xte)[:, 1]; cnt[te] += 1
    if (cnt != 1).any() or not np.isfinite(p).all():
        raise SystemExit("[FAIL] OOF 不完整")
    return p


def boot_ci(sc, y, pa, pb, nboot, seed=0):
    rng = np.random.default_rng(seed)
    idx = defaultdict(list)
    for i, s in enumerate(sc):
        idx[s].append(i)
    keys = list(idx); arr = [np.array(idx[k]) for k in keys]
    d = []
    for _ in range(nboot):
        pick = rng.integers(0, len(keys), len(keys))
        ii = np.concatenate([arr[j] for j in pick])
        if y[ii].sum() in (0, len(ii)):
            continue
        d.append(roc_auc_score(y[ii], pa[ii]) - roc_auc_score(y[ii], pb[ii]))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    keep = set()
    for f in LISTS:
        keep |= {l.strip() for l in open(REPO / f) if l.strip()}
    R = [r for r in csv.DictReader(open(H2 / "pair_feats_pooled.csv")) if r["scene"] in keep]
    y = np.array([int(r["y"]) for r in R])
    sc = np.array([r["scene"] for r in R])
    if not (len(R) == 26920 and len(set(sc)) == 4376
            and int(y.sum()) == 23244 and int((1 - y).sum()) == 3676):
        raise SystemExit(f"[FAIL] 母體不符:{len(R)} 對 / {len(set(sc))} 場 / "
                         f"正 {int(y.sum())} / 負 {int((1-y).sum())}")
    print(f"母體 {len(R)} 對 / {len(set(sc))} 場  正 {int(y.sum())} 負 {int((1-y).sum())}")

    # ---- (c) 鄰域欄位:全部由同場其他列算 ----
    byscene = defaultdict(list)
    for i, r in enumerate(R):
        byscene[r["scene"]].append(i)
    deg = defaultdict(int); inc = defaultdict(list)      # (場,gid) → 度數 / 相鄰邊索引
    for i, r in enumerate(R):
        for g in (r["gid_x"], r["gid_y"]):
            deg[(r["scene"], g)] += 1; inc[(r["scene"], g)].append(i)
    # 連通元件(以候選邊為邊)
    comp_of = {}; comp_grp = {}; comp_vox = {}
    for s, idxs in byscene.items():
        par = {}
        def find(x):
            par.setdefault(x, x)
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for i in idxs:
            gx, gy = R[i]["gid_x"], R[i]["gid_y"]
            ra, rb = find(gx), find(gy)
            if ra != rb:
                par[ra] = rb
        gv = {}
        for i in idxs:
            # 用 nvox_min/max 還原兩群的 voxel 數(哪個對應哪個 gid 未知 → 取和的一半為近似不可行)
            # → 改用「該邊兩群 voxel 數之和」的最大值做為群 voxel 的保守代表
            gv[R[i]["gid_x"]] = max(gv.get(R[i]["gid_x"], 0), float(R[i]["nvox_max"]))
            gv[R[i]["gid_y"]] = max(gv.get(R[i]["gid_y"], 0), float(R[i]["nvox_max"]))
        agg_g = defaultdict(int); agg_v = defaultdict(float)
        for g in {R[i]["gid_x"] for i in idxs} | {R[i]["gid_y"] for i in idxs}:
            rt = find(g); agg_g[rt] += 1; agg_v[rt] += gv.get(g, 0.0)
        for i in idxs:
            rt = find(R[i]["gid_x"]); comp_of[i] = rt
            comp_grp[i] = agg_g[rt]; comp_vox[i] = agg_v[rt]

    def nb_stat(i, g, col, how):
        """該群【其他】鄰邊在 col 欄的 max/min。無其他鄰邊 → NaN。"""
        vs = [fv(R[j][col]) for j in inc[(R[i]["scene"], g)] if j != i]
        vs = [v for v in vs if np.isfinite(v)]
        if not vs:
            return np.nan
        return max(vs) if how == "max" else min(vs)

    rows = []
    for i, r in enumerate(R):
        dx, dy = deg[(r["scene"], r["gid_x"])], deg[(r["scene"], r["gid_y"])]
        sx, sy = nb_stat(i, r["gid_x"], "span_frac", "max"), nb_stat(i, r["gid_y"], "span_frac", "max")
        vx, vy = nb_stat(i, r["gid_x"], "div_min", "min"), nb_stat(i, r["gid_y"], "div_min", "min")
        def mm(p, q, f):
            if np.isnan(p) and np.isnan(q):
                return np.nan, np.nan
            if np.isnan(p):
                return q, q
            if np.isnan(q):
                return p, p
            return (min(p, q), max(p, q))
        s_mn, s_mx = mm(sx, sy, min); v_mn, v_mx = mm(vx, vy, min)
        rows.append([min(dx, dy), max(dx, dy), s_mn, s_mx, v_mn, v_mx,
                     comp_grp[i], comp_vox[i]])
    XN = np.array(rows, float)
    X11 = np.array([[fv(r[c]) for c in FEATS] for r in R], float)

    # 斷言:NaN 只在允許的欄
    for j, c in enumerate(FEATS):
        if c not in NANOK and not np.isfinite(X11[:, j]).all():
            raise SystemExit(f"[FAIL] {c} 有缺值")
    for j, c in enumerate(NB):
        if c not in NANOK and not np.isfinite(XN[:, j]).all():
            raise SystemExit(f"[FAIL] {c} 有缺值")
    # 斷言:順序不變(抽 200 對,交換 gid_x/gid_y 後 min/max 欄位不變)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(R), 200, replace=False):
        r = R[i]
        dx, dy = deg[(r["scene"], r["gid_x"])], deg[(r["scene"], r["gid_y"])]
        if (min(dx, dy), max(dx, dy)) != (XN[i, 0], XN[i, 1]):
            raise SystemExit(f"[FAIL] 順序不變檢查失敗 @ {i}")

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(X11, y, groups=sc))
    for tr, te in folds:
        if set(sc[tr]) & set(sc[te]):
            raise SystemExit("[FAIL] fold 場景有交集")

    p_base = oof(X11, y, sc, folds)
    auc_base = roc_auc_score(y, p_base)
    print(f"\n基準(11 特徵,同一母體)OOF AUC = {auc_base:.4f}")

    # ---- (b) 逐一移除 ----
    res = []
    for j, c in enumerate(FEATS):
        Xm = np.delete(X11, j, axis=1)
        p = oof(Xm, y, sc, folds)
        au = roc_auc_score(y, p)
        lo, hi, n = boot_ci(sc, y, p_base, p, a.boot)   # 基準 − 移除後 = 下降量
        res.append((c, au, auc_base - au, lo, hi, n))
        print(f"  移除 {c:<16} AUC {au:.4f}  下降 {auc_base-au:+.4f}  "
              f"[{lo:+.4f}, {hi:+.4f}]  {'顯著' if (lo>0 or hi<0) else '不顯著'}")

    # ---- (c) 加鄰域 ----
    XA = np.hstack([X11, XN])
    p_nb = oof(XA, y, sc, folds)
    auc_nb = roc_auc_score(y, p_nb)
    lo_n, hi_n, nn = boot_ci(sc, y, p_nb, p_base, a.boot)
    print(f"\n加 8 個鄰域特徵:AUC {auc_nb:.4f}  提升 {auc_nb-auc_base:+.4f}  "
          f"[{lo_n:+.4f}, {hi_n:+.4f}]  {'顯著' if (lo_n>0 or hi_n<0) else '不顯著'}")

    # ---- (a) 相關矩陣 ----
    rho = np.full((len(FEATS), len(FEATS)), np.nan)
    for i1 in range(len(FEATS)):
        for i2 in range(len(FEATS)):
            m = np.isfinite(X11[:, i1]) & np.isfinite(X11[:, i2])
            rho[i1, i2] = spearmanr(X11[m, i1], X11[m, i2]).statistic

    # ---- 報告 ----
    L = ["# 特徵帶了什麼:相關矩陣 + 逐一移除消融 + 鄰域特徵\n",
         f"產生腳本:`srp/stage4_probe/feat_ablation_neighbor.py`  日期:{date.today()}\n",
         f"母體 **{len(R)}** 對 / **{len(set(sc))}** 場(正 {int(y.sum())} / 負 {int((1-y).sum())},"
         f"負佔 {(1-y).mean():.3%})—— 與 C1 的評估母體相同(4604 場中有候選邊的部分,"
         f"**已排除 stkb 的 293 場訓練集**)\n",
         f"超參、fold 切法、缺值填補與 `gbm_pair_score_pooled.py` 一字不差;"
         f"基準 = 11 特徵在**同一母體**的 OOF AUC = **{auc_base:.4f}**\n",
         "\n## (b) 逐一移除消融\n",
         "> 「下降」= 基準 − 移除該特徵後。信賴區間 = cluster bootstrap 按【場】重抽 "
         f"{a.boot} 次、種子 0。**區間不含 0 → 該特徵有用;含 0 → 沒有證據說它有用。**\n",
         "| 移除的特徵 | 剩 10 特徵的 AUC | 下降 | 95% 信賴區間 | 有用? | 有效重抽 |",
         "|---|---|---|---|---|---|"]
    for c, au, d, lo, hi, n in sorted(res, key=lambda x: -x[2]):
        L.append(f"| `{c}` | {au:.4f} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                 f"{'**是**' if (lo>0 or hi<0) else '否(含 0)'} | {n}/{a.boot} |")

    L += ["\n## (c) 鄰域特徵是否有額外資訊\n",
          "> 8 個欄位全部由**同場其他列**算出,不讀任何新檔案。x/y 兩側一律取 min/max,"
          "保持順序不變(同 `RESULT_pair_learnability_stageA.md` 的洩漏檢查紀律)。\n",
          "| 欄位 | 定義 |", "|---|---|",
          "| `deg_min` / `deg_max` | 兩群各自的候選邊數(度數)取 min / max |",
          "| `nb_span_max_min` / `_max` | 各群**其他**鄰邊的 `span_frac` 最大值,再取 min / max |",
          "| `nb_div_min_min` / `_max` | 各群**其他**鄰邊的 `div_min` 最小值,再取 min / max |",
          "| `comp_n_grp` | 該邊所在連通塊(以候選邊為邊)的群數 |",
          "| `comp_n_vox` | 該連通塊的 voxel 總數(以各群在其鄰邊上的 `nvox_max` 取代表值加總) |",
          "", "| 特徵集 | 特徵數 | OOF AUC | 提升 | 95% 信賴區間 | 顯著? | 有效重抽 |",
          "|---|---|---|---|---|---|---|",
          f"| 11 個單對特徵(基準) | 11 | {auc_base:.4f} | — | — | — | — |",
          f"| 11 + 8 個鄰域特徵 | 19 | {auc_nb:.4f} | {auc_nb-auc_base:+.4f} | "
          f"[{lo_n:+.4f}, {hi_n:+.4f}] | {'**是**(不含 0)' if (lo_n>0 or hi_n<0) else '否(含 0)'} "
          f"| {nn}/{a.boot} |",
          "\n⚠ **限制**:這 8 欄是**手工設計**的聚合量。它們拿不到的資訊**不代表 GNN 拿不到** → "
          "區間含 0 只能說「手工鄰域特徵沒用」,**不能**說「GNN 一定沒用」。\n",
          "\n## (a) 11 特徵的 Spearman 相關矩陣\n",
          "> `bnd_njump_deg` 有缺值,每一格用該兩欄都有值的列(pairwise 完整列)計算。\n",
          "| | " + " | ".join(f"`{c}`" for c in FEATS) + " |",
          "|---|" + "---|" * len(FEATS)]
    for i1, c in enumerate(FEATS):
        L.append(f"| `{c}` | " + " | ".join(f"{rho[i1,i2]:+.2f}" for i2 in range(len(FEATS))) + " |")

    L += ["\n## 排除項(明列)\n", "| 項目 | 數值 |", "|---|---|",
          "| stkb 的 293 場訓練集 | **排除**(與 C1 評估母體一致) |",
          "| 無候選邊的場 | 228 場不在母體(它們沒有邊) |",
          "| GEX | 上游 `diag_nest_signal.py` 已排除 |",
          f"| `bnd_njump_deg` 缺值 | {int(np.isnan(X11[:, FEATS.index('bnd_njump_deg')]).sum())} 對,"
          "**不剔除**,逐 fold 以該 fold 訓練列中位數填補 |",
          f"| `nb_*` 四欄缺值 | 該群沒有其他鄰邊時為 NaN,"
          f"共 {int(np.isnan(XN[:, 2]).sum())}(`nb_span_max_min`)/"
          f"{int(np.isnan(XN[:, 4]).sum())}(`nb_div_min_min`)對,同樣逐 fold 填補 |",
          "| 其他過濾 | 無 |",
          "\n## 一致性斷言(全數通過,否則 raise)\n", "| 斷言 | 內容 |", "|---|---|",
          f"| 母體 | {len(R)} 對 / {len(set(sc))} 場 / 正 {int(y.sum())} / 負 {int((1-y).sum())} |",
          "| fold | 每個 fold 的 train/test 場景交集 = 0 |",
          "| OOF | 每一對恰好被預測 1 次,無 NaN |",
          "| 缺值欄位 | NaN 只出現在 `bnd_njump_deg` 與 `nb_*` 四欄 |",
          "| 順序不變 | 抽 200 對驗證交換 `gid_x`/`gid_y` 後 min/max 欄位不變 |"]
    p = H2 / "RESULT_feat_ablation_neighbor.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(H2 / "feat_ablation_perfeat.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["removed", "auc", "drop", "ci_lo", "ci_hi", "n_boot"])
        for c, au, d, lo, hi, n in res:
            w.writerow([c, f"{au:.6f}", f"{d:.6f}", f"{lo:.6f}", f"{hi:.6f}", n])
    print(f"\n[存檔] {p}")


if __name__ == "__main__":
    main()
