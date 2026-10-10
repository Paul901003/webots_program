#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""nb_feats.py — 鄰域特徵的【唯一實作】,供 feat_ablation_neighbor.py 與 build_pair_features_nb.py 共用。

★ 新檔(2026-10-10)。由 feat_ablation_neighbor.py 的內嵌邏輯抽出,**行為一字未改**;
  抽出後該檔改為 import 本模組並重跑,確認重現 AUC 0.9752 / 0.9827(見 RESULT_feat_ablation_neighbor.md)。

8 個欄位全部由【同一場景的其他列】算出,不讀任何新檔案:
  deg_min / deg_max              兩群各自的候選邊數(度數)取 min / max
  nb_span_max_min / _max         各群【其他】鄰邊的 span_frac 最大值,再取 min / max
  nb_div_min_min / _max          各群【其他】鄰邊的 div_min 最小值,再取 min / max
  comp_n_grp                     該邊所在連通塊(以候選邊為邊)的群數
  comp_n_vox                     該連通塊的 voxel 總數
★ x/y 兩側一律取 min/max → 順序不變,避免 gid 編號洩漏群大小
  (RESULT_pair_learnability_stageA.md 查過:低 gid 群 voxel 平均 586 vs 高 gid 422)
⚠ comp_n_vox 是【近似值】:pair CSV 沒有「哪個 gid 對應哪個 voxel 數」,
  用該群在它各條鄰邊上的 nvox_max 取最大當代表值再加總 → 會高估。
⚠ nb_* 四欄在「該群沒有其他鄰邊」時為 NaN(度數 1 的群佔多數,中位度數 = 1)。
"""
from collections import defaultdict

import numpy as np

NB_COLS = ["deg_min", "deg_max", "nb_span_max_min", "nb_span_max_max",
           "nb_div_min_min", "nb_div_min_max", "comp_n_grp", "comp_n_vox"]
NB_NAN_OK = {"nb_span_max_min", "nb_span_max_max", "nb_div_min_min", "nb_div_min_max"}


def fv(v):
    """CSV 欄位 → float;空字串/nan → np.nan。"""
    return np.nan if v in ("", "nan", "NaN") else float(v)


def neighbor_feats(R):
    """R = csv.DictReader 的列清單(需有 scene / gid_x / gid_y / span_frac / div_min / nvox_max)。
    回 (XN, NB_COLS):XN 形狀 (len(R), 8),欄序同 NB_COLS。"""
    byscene = defaultdict(list)
    for i, r in enumerate(R):
        byscene[r["scene"]].append(i)
    deg = defaultdict(int)
    inc = defaultdict(list)                         # (場, gid) → 該群的鄰邊索引
    for i, r in enumerate(R):
        for g in (r["gid_x"], r["gid_y"]):
            deg[(r["scene"], g)] += 1
            inc[(r["scene"], g)].append(i)

    comp_grp = {}
    comp_vox = {}
    for s, idxs in byscene.items():
        par = {}

        def find(x):
            par.setdefault(x, x)
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        for i in idxs:
            ra, rb = find(R[i]["gid_x"]), find(R[i]["gid_y"])
            if ra != rb:
                par[ra] = rb
        gv = {}
        for i in idxs:
            gv[R[i]["gid_x"]] = max(gv.get(R[i]["gid_x"], 0), float(R[i]["nvox_max"]))
            gv[R[i]["gid_y"]] = max(gv.get(R[i]["gid_y"], 0), float(R[i]["nvox_max"]))
        agg_g = defaultdict(int)
        agg_v = defaultdict(float)
        for g in {R[i]["gid_x"] for i in idxs} | {R[i]["gid_y"] for i in idxs}:
            rt = find(g)
            agg_g[rt] += 1
            agg_v[rt] += gv.get(g, 0.0)
        for i in idxs:
            rt = find(R[i]["gid_x"])
            comp_grp[i] = agg_g[rt]
            comp_vox[i] = agg_v[rt]

    def nb_stat(i, g, col, how):
        """該群【其他】鄰邊在 col 欄的 max/min。無其他鄰邊 → NaN。"""
        vs = [fv(R[j][col]) for j in inc[(R[i]["scene"], g)] if j != i]
        vs = [v for v in vs if np.isfinite(v)]
        if not vs:
            return np.nan
        return max(vs) if how == "max" else min(vs)

    def mm(p, q):
        """兩側取 (min, max);任一為 NaN 則兩者都用另一個;皆 NaN 則 (NaN, NaN)。"""
        if np.isnan(p) and np.isnan(q):
            return np.nan, np.nan
        if np.isnan(p):
            return q, q
        if np.isnan(q):
            return p, p
        return min(p, q), max(p, q)

    rows = []
    for i, r in enumerate(R):
        dx, dy = deg[(r["scene"], r["gid_x"])], deg[(r["scene"], r["gid_y"])]
        sx = nb_stat(i, r["gid_x"], "span_frac", "max")
        sy = nb_stat(i, r["gid_y"], "span_frac", "max")
        vx = nb_stat(i, r["gid_x"], "div_min", "min")
        vy = nb_stat(i, r["gid_y"], "div_min", "min")
        s_mn, s_mx = mm(sx, sy)
        v_mn, v_mx = mm(vx, vy)
        rows.append([min(dx, dy), max(dx, dy), s_mn, s_mx, v_mn, v_mx,
                     comp_grp[i], comp_vox[i]])
    XN = np.array(rows, float)

    # 斷言:順序不變(度數欄位是 min/max,交換 gid 不變)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(R), min(200, len(R)), replace=False):
        r = R[i]
        dx, dy = deg[(r["scene"], r["gid_x"])], deg[(r["scene"], r["gid_y"])]
        if (min(dx, dy), max(dx, dy)) != (XN[i, 0], XN[i, 1]):
            raise ValueError(f"順序不變檢查失敗 @ 列 {i}")
    return XN, list(NB_COLS)
