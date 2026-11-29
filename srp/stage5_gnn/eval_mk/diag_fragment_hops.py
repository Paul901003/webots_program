#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_fragment_hops.py — 碎片在 Voronoi 圖上離「自己物體的主體大群」幾跳;和成功併回的小群比較。

★ 新檔(2026-11-27,使用者:「統計碎片的直接鄰居有沒有主體大群」)。唯讀;寫本目錄 RESULT_fragment_hops.md。
定義(不設 voxel 門檻):
  物體 = GT 長框多數決(同 eval_object_level / diag_fragment_edges);主體大群 = 該物體 voxel 最多的那個【合併前群】。
  碎片 = v3 合併後同物體的非最大實例(同 diag_fragment_edges);碎片的跳數 = 其所有合併前群到主體大群的最短 Voronoi 跳數取最小。
  對照組 = 合併前 voxel 數 ≤ 碎片 voxel 數 p90 的群中,合併後**有**併進自己物體最大實例者(成功併回的小群),跳數同法。
Voronoi 圖 = data/eval/gnn_graph_v3/<場>.npz 的邊(與訓練、合併用的同一張圖)。GEX 物體不計。
"""
import json, re
from collections import defaultdict, deque, Counter
from datetime import datetime
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}


def hops(adj, src, dst):
    if src == dst: return 0
    seen = {src}; q = deque([(src, 0)])
    while q:
        u, d = q.popleft()
        for v in adj[u]:
            if v == dst: return d + 1
            if v not in seen: seen.add(v); q.append((v, d + 1))
    return None


frag = defaultdict(list); ctrl = defaultdict(list); fsz = []
items = []
for sc in (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split():
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    post = np.load(EV / f"srp_hull_divB_t101_v3p9_{g}" / sc / "instances.npz")["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gl = gz["labels"]
    z = np.load(EV / "gnn_graph_v3" / f"{sc}.npz"); gid = [int(x) for x in z["n_gid"]]
    adj = defaultdict(set)
    for s, d in zip(z["e_src"], z["e_dst"]):
        adj[gid[s]].add(gid[d]); adj[gid[d]].add(gid[s])
    gobj, gsz, ginst = {}, {}, {}
    for b in gid:
        m = base == b; gsz[b] = int(m.sum()); ginst[b] = int(np.unique(post[m])[0]); t = gl[m]; t = t[(t >= 1) & (t <= N)]
        gobj[b] = int(np.bincount(t).argmax()) if t.size else None
    comp = defaultdict(set)
    for b in gid: comp[ginst[b]].add(b)
    iobj = {}
    for k, bs in comp.items():
        m = post == k; t = gl[m]; t = t[(t >= 1) & (t <= N)]
        iobj[k] = int(np.bincount(t).argmax()) if t.size else None
    for o in set(v for v in iobj.values() if v is not None):
        if i2n[o].split("_", 1)[-1] in GEX: continue
        insts = sorted([k for k, v in iobj.items() if v == o], key=lambda k: -int((post == k).sum()))
        ogroups = [b for b in gid if gobj[b] == o]
        if not ogroups: continue
        big = max(ogroups, key=lambda b: gsz[b])
        for k in insts[1:]:
            h = [hops(adj, b, big) for b in comp[k]]; h = [x for x in h if x is not None]
            frag[g].append(min(h) if h else None); fsz.append(int((post == k).sum()))
        for b in comp[insts[0]]:
            if b != big: items.append((g, b, gsz[b], hops(adj, b, big)))
p90 = int(np.percentile(fsz, 90))
for g, b, s, h in items:
    if s <= p90: ctrl[g].append(h)
BINS = [1, 2, 3, 4]
def row(name, g, L):
    c = Counter("無路徑" if h is None else (f"{h}" if h < 4 else "≥4") for h in L); n = len(L)
    cells = [f"{c[k]}({c[k]/max(n,1):.2f})" for k in ("1", "2", "3", "≥4", "無路徑")]
    return f"| {g} | {name} | {n} | " + " | ".join(cells) + " |"
L = ["# 碎片到自己物體主體大群的 Voronoi 跳數\n", f"- 產生:`srp/stage5_gnn/eval_mk/diag_fragment_hops.py`,{datetime.now().isoformat(timespec='seconds')};4,350 場;GEX 不計。",
     f"- 主體大群 = 該物體 voxel 最多的合併前群;對照組 = voxel 數 ≤ {p90}(碎片大小 p90)且有併進自己物體最大實例的合併前群。網路 2 層 = 判斷時看得到 2 跳內。\n",
     "| 組 | 類別 | 數量 | 1 跳(直接鄰居) | 2 跳 | 3 跳 | ≥4 跳 | 無路徑 |", "|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    L.append(row("碎片(沒併回)", g, frag[g])); L.append(row("對照:成功併回的小群", g, ctrl[g]))
(H / "RESULT_fragment_hops.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
