#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_fragment_cause.py — 合併後同一物體剩好幾塊:多出來的那塊為什麼沒併進主體(建圖沒邊 / 網路分數低 / 訓練標籤說不該併)。

★ 新檔(2026-11-28,使用者:「好」查碎片原因)。唯讀;寫本目錄 RESULT_fragment_cause_<tag>.md。
物體 = GT 網格歸屬(srp_hull_meshowner_am1)多數決(群/實例的主物體);主體 = 以該物體為主物體的最大實例;碎塊 = 其他以它為主物體的實例。
對每個碎塊:它的群與主體的群之間有沒有候選邊(建圖);有的話最大 OOF 分數、這些邊的訓練標籤 e_y(1 該併/0 不該併/−1 無物體/−2 GEX);
  沒有直接邊時,圖上到主體要幾跳(BFS,−1 = 到不了);碎塊大小(真實 voxel)。
用法:diag_fragment_cause.py <tag> <分群 root 前綴> <合併 root 前綴> <圖目錄> <分數 csv 前綴(接 _<g>.csv)>
"""
import csv, json, re, sys
from collections import defaultdict, deque, Counter
from datetime import datetime
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"; S2 = R / "srp" / "stage2_instances"
tag, BASE, POST, GDIR, SCP = sys.argv[1:6]
SC = {}
for g in ("stkb", "occb", "nb"):
    for r in csv.DictReader(open(S2 / f"{SCP}_{g}.csv")):
        x, y = int(r["gid_x"]), int(r["gid_y"]); SC[(r["scene"], min(x, y), max(x, y))] = float(r["prob"])
A = defaultdict(Counter); SZ = defaultdict(list)
for sc in (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split():
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"{BASE}_{g}" / sc / "instances.npz")["labels"]; post = np.load(EV / f"{POST}_{g}" / sc / "instances.npz")["labels"]
    oz = np.load(EV / "srp_hull_meshowner_am1" / sc / "owner.npz"); ow = oz["owner"]; N = len(json.loads(str(oz["build_meta"]))["labelmap"])
    m = base > 0
    if not np.array_equal(m, post > 0): raise AssertionError(f"{sc}: 合併前後有群號 voxel 不同")
    b = base[m]; p = post[m]; o = ow[m]; real = (o >= 1) & (o <= N)
    comp = defaultdict(set)
    for k in np.unique(b):
        pk = np.unique(p[b == k])
        if len(pk) != 1: raise AssertionError(f"{sc}: 群 {k} 分到多個實例")
        comp[int(pk[0])].add(int(k))
    imain, ireal = {}, {}
    for i in comp:
        rr = o[(p == i) & real]; ireal[i] = int(rr.size); imain[i] = int(np.bincount(rr).argmax()) if rr.size else 0
    G = np.load(EV / GDIR / f"{sc}.npz"); gid = G["n_gid"]; adj = defaultdict(set); ey = {}
    for a_, c_, y_ in zip(G["e_src"], G["e_dst"], G["e_y"]):
        u, v = int(gid[a_]), int(gid[c_]); adj[u].add(v); adj[v].add(u); ey[(min(u, v), max(u, v))] = int(y_)
    by = defaultdict(list)
    for i, mo in imain.items():
        if mo: by[mo].append(i)
    for mo, L_ in by.items():
        if len(L_) < 2: continue
        L_.sort(key=lambda i: -ireal[i]); mg = set().union(*[comp[L_[0]]])
        for i in L_[1:]:
            fg = comp[i]; de = [(min(a, c), max(a, c)) for a in fg for c in adj[a] if c in mg]
            a = A[g]; a["碎塊"] += 1; SZ[g].append(ireal[i])
            if not de:
                seen = set(fg); dq = deque((x, 0) for x in fg); hop = -1
                while dq:
                    u, h = dq.popleft()
                    if u in mg: hop = h; break
                    for v in adj[u]:
                        if v not in seen: seen.add(v); dq.append((v, h + 1))
                a["沒有直接邊:圖上到不了主體" if hop < 0 else "沒有直接邊:但圖上連得到(≥2 跳)"] += 1
            else:
                pm = max(SC.get((sc,) + e, -1) for e in de); ys = Counter(ey[e] for e in de)
                a["有直接邊"] += 1
                a["有直接邊:最大分數≤0.9" if pm <= 0.9 else "有直接邊:最大分數>0.9(異常)"] += 1
                if 1 in ys: a["有直接邊:其中有標籤1(該併)"] += 1
                else: a["有直接邊:沒有標籤1(訓練標籤說不該併/無物體)"] += 1
cols = ["碎塊", "沒有直接邊:圖上到不了主體", "沒有直接邊:但圖上連得到(≥2 跳)", "有直接邊", "有直接邊:最大分數≤0.9", "有直接邊:最大分數>0.9(異常)", "有直接邊:其中有標籤1(該併)", "有直接邊:沒有標籤1(訓練標籤說不該併/無物體)"]
L = [f"# 合併後的碎塊為什麼沒併進主體({tag})\n", f"- 產生:`srp/stage5_gnn/eval_mk/diag_fragment_cause.py {' '.join(sys.argv[1:])}`,{datetime.now().isoformat(timespec='seconds')};4,350 場;物體 = GT 網格歸屬多數決。\n",
     "| 組 | " + " | ".join(cols) + " | 碎塊真實 voxel 中位 | 碎塊真實 voxel = 0 |", "|---|" + "---|" * (len(cols) + 2)]
for g in ("stkb", "occb", "nb"):
    a = A[g]; z = np.array(SZ[g]) if SZ[g] else np.zeros(1)
    L.append(f"| {g} | " + " | ".join(str(a[c]) for c in cols) + f" | {np.median(z):.0f} | {int((z == 0).sum())} |")
(H / f"RESULT_fragment_cause_{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
