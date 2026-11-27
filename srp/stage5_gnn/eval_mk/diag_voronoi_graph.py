#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_voronoi_graph.py — 量「沿 hull 表面最近」的 Voronoi 建圖:群與群之間會不會有邊、碎片能不能連到自己物體的主群。

★ 新檔(2026-11-27,使用者:「沿表面最近的先量看看」;設計見 DESIGN_merge_gnn_v3_20261127.md §1(c))。唯讀;輸出 CSV 到 stdout。
節點 = 合併前的群(srp_hull_semclusterMKks_r640f16_am1_<g> 的 labels>0;全在表面 voxel 上)。
分區:只在 hull 表面 voxel(srp_hull_mv2_v12_am1 surface∧occupancy)上,從所有有群號的 voxel 同時出發,
  每一步把「還沒分區、26 鄰接到已分區」的表面 voxel 歸給鄰居(=沿表面走的步數最近;同步數平手時取鄰居中最大的群號,
  ndimage.grey_dilation 的 max 規則 —— 平手規則是本檔的選擇,論文沒有)。走不到的表面 voxel(該片表面沒有任何群)維持 0。
  群的 voxel 本身不變,分區只用來判斷相鄰,不產生群號。
邊:兩個區塊有任一對表面 voxel 26 鄰接 → 兩群相鄰。
主群:每個 GT 物體(長框標籤多數決)在合併前最大的群。碎片 = 分群時 <50 voxel 的小塊(small_mask)。
每場一列:群數、Voronoi 邊數、conn3d 邊數(merge 分數檔的 key)、沒有任何 Voronoi 邊的群數、
  碎片數、碎片有 Voronoi 邊直連自己物體主群的數、conn3d 直連的數、碎片 2 步內(經一個中間群)可到主群的數、
  Voronoi 邊依長框標籤的「同物體/不同物體/有一端無物體」數。
用法:./diag_voronoi_graph.py <場...>
"""
import csv, json, re, sys
from collections import defaultdict
from itertools import product
from pathlib import Path
import numpy as np
from scipy import ndimage
REPO = Path(__file__).resolve().parents[3]; EVAL = REPO / "data" / "eval"; S2 = REPO / "srp" / "stage2_instances"
ST = ndimage.generate_binary_structure(3, 3)
OFF = [o for o in product((-1, 0, 1), repeat=3) if o > (0, 0, 0)]


def conn3d_keys(g):
    d = defaultdict(set)
    for r in csv.DictReader(open(S2 / f"pair_score_mk_pbn_lr1e4_{g}.csv")):
        x, y = int(r["gid_x"]), int(r["gid_y"]); d[r["scene"]].add((min(x, y), max(x, y)))
    return d


def main():
    C3 = {g: conn3d_keys(g) for g in ("stkb", "occb", "nb")}
    w = csv.writer(sys.stdout)
    w.writerow(["scene", "group", "n_groups", "n_vor_edges", "n_c3_edges", "groups_no_vor_edge", "n_frag", "frag_vor_main", "frag_c3_main",
                "frag_vor_main_2hop", "vor_same", "vor_diff", "vor_noobj", "surf_unreached"])
    for sc in sys.argv[1:]:
        g = re.match(r"([a-z]+)\d_", sc).group(1)
        z = np.load(EVAL / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz"); lab = z["labels"].astype(np.int32); sm = z["small_mask"]
        hz = np.load(EVAL / "srp_hull_mv2_v12_am1" / sc / "hull.npz"); surf = hz["surface"].astype(bool) & hz["occupancy"].astype(bool)
        if ((lab > 0) & ~surf).any():
            raise ValueError(f"{sc}: 群 voxel 不在表面")
        reg = lab.copy()
        while True:
            grow = ndimage.grey_dilation(reg, footprint=ST)
            new = surf & (reg == 0) & (grow > 0)
            if not new.any():
                break
            reg[new] = grow[new]
        E = set()
        sh = reg.shape
        for dx, dy, dz in OFF:
            a = reg[max(-dx, 0):sh[0] - max(dx, 0), max(-dy, 0):sh[1] - max(dy, 0), max(-dz, 0):sh[2] - max(dz, 0)]
            b = reg[max(dx, 0):, max(dy, 0):, max(dz, 0):][:a.shape[0], :a.shape[1], :a.shape[2]]
            m = (a > 0) & (b > 0) & (a != b)
            E |= set(zip(np.minimum(a[m], b[m]).tolist(), np.maximum(a[m], b[m]).tolist()))
        gids = [int(k) for k in np.unique(lab[lab > 0])]
        nb = defaultdict(set)
        for x, y in E:
            nb[x].add(y); nb[y].add(x)
        gz = np.load(EVAL / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); N = len(json.loads(str(gz["build_meta"]))["labelmap"]); gl = gz["labels"]
        obj, size = {}, {}
        for k in gids:
            m = lab == k; size[k] = int(m.sum()); t = gl[m]; t = t[(t >= 1) & (t <= N)]
            obj[k] = int(np.bincount(t).argmax()) if t.size else None
        main = {}
        for k in gids:
            if obj[k] is not None and (obj[k] not in main or size[k] > size[main[obj[k]]]):
                main[obj[k]] = k
        c3 = C3[g].get(sc, set())
        frag = [k for k in gids if size[k] < 50 and sm[lab == k].all()]
        fv = fc = f2 = 0
        for k in frag:
            mk = main.get(obj[k])
            if mk is None or mk == k:
                continue
            fv += mk in nb[k]; fc += (min(k, mk), max(k, mk)) in c3
            f2 += (mk in nb[k]) or any(mk in nb[j] for j in nb[k])
        same = sum(1 for x, y in E if obj[x] is not None and obj[y] is not None and obj[x] == obj[y])
        noobj = sum(1 for x, y in E if obj[x] is None or obj[y] is None)
        w.writerow([sc, g, len(gids), len(E), len(c3), sum(1 for k in gids if not nb[k]), len(frag), fv, fc, f2, same, len(E) - same - noobj, noobj,
                    int((surf & (reg == 0)).sum())])
        sys.stdout.flush()


if __name__ == "__main__":
    main()
