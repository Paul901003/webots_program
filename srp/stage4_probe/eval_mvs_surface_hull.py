#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_mvs_surface_hull.py — MVS 修正殼(srp_hull_mvssurf_r640f16_am1)vs 現行標記(srp_hull_mvsconfirm0_r640f16_am1),真值 = GT 網格。

★ 新檔(2026-11-28,使用者同意規格)。唯讀;寫本目錄 RESULT_mvs_surface_hull[_n<N>].md。
真值 srp_hull_meshowner_am1(0 鬼影、1..N 物體、N+1 接觸面)。
指標:(a) 殼 voxel 數、真實/鬼影;(b) 新增 voxel(新殼有、現行沒有)的真實比例;
  (c) 真實殼 voxel 平均有幾個視角 MVS 點落入(support_views);
  (d) 斷掉:每個 GT 物體的真實殼 voxel 做 26 連通,算連通塊數(1 = 沒斷);另列「只有 1 塊的物體比例」。
用法:eval_mvs_surface_hull.py <場清單檔>
"""
import json, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy import ndimage
H = Path(__file__).resolve().parent; R = H.parents[1]; EV = R / "data" / "eval"; ST = np.ones((3, 3, 3), bool)
S = Path(sys.argv[1]).read_text().split()
A = defaultdict(Counter); PC = defaultdict(list)
for sc in S:
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    oz = np.load(EV / "srp_hull_meshowner_am1" / sc / "owner.npz"); ow = oz["owner"]; N = len(json.loads(str(oz["build_meta"]))["labelmap"])
    cur = np.load(EV / "srp_hull_mvsconfirm0_r640f16_am1" / sc / "instances.npz"); new = np.load(EV / "srp_hull_mvssurf_r640f16_am1" / sc / "instances.npz")
    if not np.array_equal(cur["support_views"], new["support_views"]): raise AssertionError(f"{sc}: 兩版 support_views 不同(同一份 MVS 應相同)")
    sup = new["support_views"]; real = (ow >= 1) & (ow <= N); ghost = ow == 0
    for nm, sh in (("現行標記(原殼上)", cur["labels"] == 1), ("MVS修正殼", new["labels"] == 1)):
        a = A[(nm, g)]; a["殼voxel"] += int(sh.sum()); a["真實"] += int((sh & real).sum()); a["鬼影"] += int((sh & ghost).sum()); a["接觸面"] += int((sh & (ow == N + 1)).sum())
        a["真實殼voxel的support合計"] += int(sup[sh & real].sum())
        for k in range(1, N + 1):
            m = sh & (ow == k)
            if not m.any(): a["沒有殼的物體"] += 1; continue
            _, n = ndimage.label(m, ST); a["物體"] += 1; a["連通塊合計"] += n; a["只有1塊的物體"] += int(n == 1); PC[(nm, g)].append(n)
    add = (new["labels"] == 1) & ~(cur["labels"] == 1)
    a = A[("新增", g)]; a["新增voxel"] += int(add.sum()); a["新增_真實"] += int((add & real).sum()); a["新增_鬼影"] += int((add & ghost).sum())
    A[("場", g)]["場"] += 1
L = ["# MVS 修正殼 vs 現行標記(原殼上)\n", f"- 產生:`srp/stage4_probe/eval_mvs_surface_hull.py`,{datetime.now().isoformat(timespec='seconds')};{len(S)} 場;真值 srp_hull_meshowner_am1;兩版用同一份 MVS 支持(已逐 voxel 斷言相同)。",
     "- 連通塊 = 每個 GT 物體的真實殼 voxel 做 26 連通;1 塊 = 表面沒斷。\n",
     "| 版本 | 組 | 場 | 殼voxel | 真實 | 鬼影 | 鬼影比例 | 接觸面 | 真實殼voxel平均支持視角 | 物體 | 沒有殼的物體 | 每物體連通塊 平均 | 中位 | 只有1塊的物體 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    for nm in ("現行標記(原殼上)", "MVS修正殼"):
        a = A[(nm, g)]; pc = PC[(nm, g)]
        L.append(f"| {nm} | {g} | {A[('場', g)]['場']} | {a['殼voxel']} | {a['真實']} | {a['鬼影']} | {a['鬼影']/max(a['殼voxel'],1):.1%} | {a['接觸面']} | {a['真實殼voxel的support合計']/max(a['真實'],1):.2f} | "
                 f"{a['物體']} | {a['沒有殼的物體']} | {a['連通塊合計']/max(a['物體'],1):.2f} | {np.median(pc) if pc else '—'} | {a['只有1塊的物體']}({a['只有1塊的物體']/max(a['物體'],1):.1%}) |")
L += ["\n| 組 | 新增voxel(修正殼有、現行沒有) | 其中真實 | 其中鬼影 | 真實比例 |", "|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    a = A[("新增", g)]; L.append(f"| {g} | {a['新增voxel']} | {a['新增_真實']} | {a['新增_鬼影']} | {a['新增_真實']/max(a['新增voxel'],1):.1%} |")
out = H / f"RESULT_mvs_surface_hull_n{len(S)}.md"; out.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
