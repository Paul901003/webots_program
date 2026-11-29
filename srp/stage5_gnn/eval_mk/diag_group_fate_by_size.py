#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_group_fate_by_size.py — 合併前語意群(依 voxel 數分箱)在合併後的去向。
★ 新檔(2026-11-28,使用者:「多數的 1 個 voxel 會被判正確嗎?還是變獨立實例?」)。唯讀;寫本目錄 RESULT_group_fate_by_size.md。
群的物體 = 群 voxel 在 GT 長框標籤 1..N 的多數決(同 eval_object_level);實例的物體 = 實例 voxel 多數決;物體的主實例 = 以它為物體的最大實例。
去向:併進正確主實例(群所在實例 = 自己物體的主實例,且實例含 ≥2 個群)/ 正確但自己就是主實例(單群成主實例)/
     獨立或碎片實例(所在實例以自己物體為主但不是最大)/ 併進別的物體(所在實例的物體 ≠ 群的物體)/ 群無物體標籤。
用法:diag_group_fate_by_size.py <合併結果 root 前綴,例 srp_hull_divB_t101_v4p9>
"""
import json, re, sys
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"
POST = sys.argv[1]
BINS = [(1, 1), (2, 10), (11, 50), (51, 10**9)]
C = defaultdict(Counter)
for sc in (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split():
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    post = np.load(EV / f"{POST}_{g}" / sc / "instances.npz")["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); N = len(json.loads(str(gz["build_meta"]))["labelmap"]); gl = gz["labels"]
    m = base > 0; b = base[m]; p = post[m]; t = gl[m]; ok = (t >= 1) & (t <= N)
    g2i = {}
    for k in np.unique(b):
        pk = np.unique(p[b == k])
        if len(pk) != 1: raise AssertionError(f"{sc}: 群 {k} 分到多個實例 {pk}")
        g2i[int(k)] = int(pk[0])
    ngrp = Counter(g2i.values())
    def obj(mask):
        tt = t[mask & ok]
        return int(np.bincount(tt).argmax()) if tt.size else 0
    iobj = {i: obj(p == i) for i in set(g2i.values())}; isz = {i: int((p == i).sum()) for i in iobj}
    main = {}
    for i, o in iobj.items():
        if o and (o not in main or isz[i] > isz[main[o]]): main[o] = i
    for k, i in g2i.items():
        n = int((b == k).sum()); go = obj(b == k)
        bn = next(f"{lo}" if lo == hi else (f"{lo}–{hi}" if hi < 10**9 else f">{lo-1}") for lo, hi in BINS if lo <= n <= hi)
        if go == 0: c = "群無物體標籤"
        elif iobj[i] != go: c = "併進別的物體"
        elif main.get(go) != i: c = "獨立或碎片實例"
        elif ngrp[i] >= 2: c = "併進正確主實例"
        else: c = "自己就是主實例(單群)"
        C[(g, bn)][c] += 1
cats = ["併進正確主實例", "自己就是主實例(單群)", "獨立或碎片實例", "併進別的物體", "群無物體標籤"]
L = [f"# 合併前語意群依大小的去向({POST})\n", f"- 產生:`srp/stage5_gnn/eval_mk/diag_group_fate_by_size.py {POST}`,{datetime.now().isoformat(timespec='seconds')};4,350 場;物體對應 = GT 長框標籤多數決。\n",
     "| 組 | 群大小(voxel) | 群數 | " + " | ".join(cats) + " |", "|---|---|---|" + "---|" * len(cats)]
for g in ("stkb", "occb", "nb"):
    for lo, hi in BINS:
        bn = f"{lo}" if lo == hi else (f"{lo}–{hi}" if hi < 10**9 else f">{lo-1}")
        c = C[(g, bn)]; n = sum(c.values())
        L.append(f"| {g} | {bn} | {n} | " + " | ".join(f"{c[x]}({c[x]/max(n,1):.1%})" for x in cats) + " |")
out = H / f"RESULT_group_fate_by_size_{POST}.md"; out.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
