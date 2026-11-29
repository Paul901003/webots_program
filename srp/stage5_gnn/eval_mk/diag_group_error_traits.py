#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_group_error_traits.py — 小群(≤50 voxel)合併後「正確 / 碎片 / 併錯」三類的幾何與圖特徵比較(v4 seed0 p0.9)。

★ 新檔(2026-11-28,使用者同意規格)。唯讀;寫本目錄 RESULT_group_error_traits.md。
三類定義同 diag_group_fate_by_size.py:正確 = 併進自己物體的主實例(實例含 ≥2 群);碎片 = 所在實例以自己物體為主但非最大;
  併錯 = 所在實例的物體 ≠ 群的物體。(單群主實例、群無物體標籤不列入)
「主體」= 自己物體主實例裡除了這個群以外的 voxel(正確類也排除自己,才能量到「旁邊的主體」)。
特徵:距離 = 群 voxel 到主體 voxel 的最短歐氏距離(voxel 單位;≤√3 即 26 鄰接);同連通塊 = hull 實心 occupancy 26 連通下是否同塊;
  圖跳數 = Voronoi 圖上到主體任一群的最少邊數(BFS);直接邊 = 是否與主體群有邊、其中 v4 分數最大值與該邊 CLIP cosine;
  併錯另量:到所在(錯的)實例其餘 voxel 的距離,與到自己主體距離比較。
來源:群 srp_hull_semclusterMKks_r640f16_am1_{g};合併 srp_hull_divB_t101_v4p9_{g};hull srp_hull_mv2_v12_am1;圖 gnn_graph_v3;
  標籤 srp_hull_gtbboxgrow_am1;分數 pair_score_v4_pbn_lr1e4_{g}.csv(OOF)。
"""
import csv, json, re
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"; S2 = R / "srp" / "stage2_instances"
SC = {}
for g in ("stkb", "occb", "nb"):
    for r in csv.DictReader(open(S2 / f"pair_score_v4_pbn_lr1e4_{g}.csv")):
        x, y = int(r["gid_x"]), int(r["gid_y"]); SC[(r["scene"], min(x, y), max(x, y))] = float(r["prob"])
FATE_CHECK = defaultdict(int); rows = []


def mindist(tree, pts_ids, q, own):
    """q 各點到 tree 中「非 own 群」點的最短距離。"""
    k = min(len(pts_ids), len(q) + 1)
    d, i = tree.query(q, k=k)
    d = np.atleast_2d(d.T).T if k == 1 else d; i = np.atleast_2d(i.T).T if k == 1 else i
    d = np.where(pts_ids[i] == own, np.inf, d)
    return float(d.min())


for sc in (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split():
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    post = np.load(EV / f"srp_hull_divB_t101_v4p9_{g}" / sc / "instances.npz")["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); N = len(json.loads(str(gz["build_meta"]))["labelmap"]); gl = gz["labels"]
    occ = np.load(EV / "srp_hull_mv2_v12_am1" / sc / "hull.npz")["occupancy"]
    comp, _ = ndimage.label(occ, structure=np.ones((3, 3, 3)))
    m = base > 0; b = base[m]; p = post[m]; t = gl[m]; ok = (t >= 1) & (t <= N); X = np.array(np.nonzero(m)).T
    if (comp[m] == 0).any(): raise AssertionError(f"{sc}: 有群 voxel 不在 occupancy 內")
    g2i = {}
    for k in np.unique(b):
        pk = np.unique(p[b == k])
        if len(pk) != 1: raise AssertionError(f"{sc}: 群 {k} 分到多個實例 {pk}")
        g2i[int(k)] = int(pk[0])
    ngrp = defaultdict(int)
    for i in g2i.values(): ngrp[i] += 1
    def obj(mask):
        tt = t[mask & ok]
        return int(np.bincount(tt).argmax()) if tt.size else 0
    iobj = {i: obj(p == i) for i in set(g2i.values())}; isz = {i: int((p == i).sum()) for i in iobj}
    main = {}
    for i, o in iobj.items():
        if o and (o not in main or isz[i] > isz[main[o]]): main[o] = i
    i2g = defaultdict(set)
    for k, i in g2i.items(): i2g[i].add(k)
    trees = {}
    def tree(i):
        if i not in trees:
            sel = p == i; trees[i] = (cKDTree(X[sel]), b[sel])
        return trees[i]
    G = np.load(EV / "gnn_graph_v3" / f"{sc}.npz"); gid = G["n_gid"]; adj = defaultdict(set); ecl = {}
    for a, c, f in zip(G["e_src"], G["e_dst"], G["e_feat"]):
        u, v = int(gid[a]), int(gid[c]); adj[u].add(v); adj[v].add(u); ecl[(min(u, v), max(u, v))] = float(f[8])
    for k, i in g2i.items():
        sel = b == k; n = int(sel.sum())
        if n > 50: continue
        go = obj(sel)
        if go == 0: continue
        if iobj[i] != go: c = "併錯"
        elif main.get(go) != i: c = "碎片"
        elif ngrp[i] >= 2: c = "正確"
        else: continue
        FATE_CHECK[(g, c)] += 1
        mi = main.get(go)
        if mi is None:
            continue
        tgt = i2g[mi] - {k}
        if not tgt: continue
        q = X[sel]; tr, ids = tree(mi)
        dmain = mindist(tr, ids, q, k)
        sc_comp = set(comp[tuple(q.T)].tolist()); mc = set(comp[tuple(X[(p == mi) & (b != k)].T)].tolist())
        seen = {k}; dq = deque([(k, 0)]); hop = -1
        while dq:
            u, h = dq.popleft()
            if u in tgt: hop = h; break
            for v in adj[u]:
                if v not in seen: seen.add(v); dq.append((v, h + 1))
        de = [(SC.get((sc, min(k, v), max(k, v))), ecl[(min(k, v), max(k, v))]) for v in adj[k] if v in tgt]
        de = [x for x in de if x[0] is not None]
        dhost = ""
        if c == "併錯":
            trh, idh = tree(i); dhost = mindist(trh, idh, q, k)
        bn = "1" if n == 1 else ("2–10" if n <= 10 else "11–50")
        rows.append(dict(group=g, bin=bn, cls=c, d=dmain, adj=dmain <= 3 ** 0.5 + 1e-6, same=bool(sc_comp & mc), hop=hop,
                         direct=bool(de), pmax=(max(x[0] for x in de) if de else None), clip=(max(x[1] for x in de) if de else None), dhost=dhost))
FATE = {("stkb", "正確"): 71322, ("stkb", "碎片"): 2208, ("stkb", "併錯"): 4260, ("occb", "正確"): 58175, ("occb", "碎片"): 114, ("occb", "併錯"): 389,
        ("nb", "正確"): 55591, ("nb", "碎片"): 198, ("nb", "併錯"): 68}
for kk, v in FATE.items():
    if FATE_CHECK[kk] != v: raise AssertionError(f"{kk}: {FATE_CHECK[kk]} != 去向表 {v}")
med = lambda a: (f"{np.median(a):.2f}" if len(a) else "—")
pct = lambda a: (f"{np.mean(a):.1%}" if len(a) else "—")
L = ["# 小群(≤50 voxel)合併後三類的特徵比較(v4 seed0 p0.9)\n",
     f"- 產生:`srp/stage5_gnn/eval_mk/diag_group_error_traits.py`,{datetime.now().isoformat(timespec='seconds')};4,350 場;三類群數已與 RESULT_group_fate_by_size 核對一致。",
     "- 只列自己物體有主實例、且主實例除自己外還有別的群者(量得到「主體」);距離單位 voxel,≤√3 = 26 鄰接。\n",
     "| 組 | 群大小 | 類別 | 群數 | 與主體 26 鄰接 | 與主體同一 occupancy 連通塊 | 到主體距離 中位 | 圖跳數 中位 | 圖上到不了主體 | 與主體有直接邊 | 直接邊 v4 分數 中位 | 直接邊 CLIP cos 中位 | 併錯:到錯實例距離 中位 | 併錯:錯實例比主體近 |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    for bn in ("1", "2–10", "11–50"):
        for c in ("正確", "碎片", "併錯"):
            X_ = [r for r in rows if r["group"] == g and r["bin"] == bn and r["cls"] == c]
            hops = [r["hop"] for r in X_ if r["hop"] >= 0]
            pm = [r["pmax"] for r in X_ if r["pmax"] is not None]; cl = [r["clip"] for r in X_ if r["clip"] is not None]
            dh = [r["dhost"] for r in X_ if r["dhost"] != ""]
            closer = [r["dhost"] < r["d"] for r in X_ if r["dhost"] != ""]
            L.append(f"| {g} | {bn} | {c} | {len(X_)} | {pct([r['adj'] for r in X_])} | {pct([r['same'] for r in X_])} | {med([r['d'] for r in X_])} | {med(hops)} | "
                     f"{sum(r['hop'] < 0 for r in X_)} | {pct([r['direct'] for r in X_])} | {med(pm)} | {med(cl)} | {med(dh) if c == '併錯' else '—'} | {pct(closer) if c == '併錯' else '—'} |")
(H / "RESULT_group_error_traits.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
