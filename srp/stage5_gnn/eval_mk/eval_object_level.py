#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_object_level.py — 物體層級:每個 GT 物體有沒有自己的實例、多出來的實例有幾個(以 GT 長框標籤多數決對應)。

★ 新檔(2026-11-27,使用者:「不該併有沒有影響到物體層級?」)。唯讀;寫本目錄 RESULT_object_level.md。
對應:預測實例 → 物體 = 實例 voxel 在 srp_hull_gtbboxgrow_am1 中 1..N 標籤的多數(同訓練標籤);沒有 1..N voxel → 「無物體」。
  找到 = 有 ≥1 個實例對到該物體;沒找到 = 沒有(被吞進別的物體或消失);多出 = 對到同物體的第 2 個以後(過切)+ 無物體實例。
  GEX 物體:不算進物體數;對到 GEX 的實例不計多出。
  長框版的 labels 1..M 為實例(重疊 M+1/邊界 M+2 不算任何實例)。
另列「實例大小」:多出來的實例 voxel 數分布(中位/最大)。
"""
import json, os, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
C4 = {"stkb": "srp_hull_divB_t101_c4pbnlr1e490", "occb": "srp_hull_divB_t101_occbc4pbnlr1e490", "nb": "srp_hull_divB_t101_nbc4pbnlr1e490"}
V = [("c4", lambda g: C4[g], False),
     ("v3 p0.9", lambda g: f"srp_hull_divB_t101_v3p9_{g}", False), ("v3 p0.9 + 長框", lambda g: f"srp_hull_predbboxgrow_v3p9_{g}", True),
     ("v4 p0.9", lambda g: f"srp_hull_divB_t101_v4p9_{g}", False)]
scenes = (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split()
A = defaultdict(lambda: defaultdict(int)); SZ = defaultdict(list); MISS = defaultdict(list)
for sc in scenes:
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gl = gz["labels"]; gex = {k for k, v in i2n.items() if v.split("_", 1)[-1] in GEX}
    for name, f, grown in V:
        z = np.load(EV / f(g) / sc / "instances.npz"); lab = z["labels"]
        M = len(json.loads(str(z["build_meta"]))["labelmap"]) if grown else None
        ids = [int(k) for k in np.unique(lab[lab > 0]) if not grown or k <= M]
        by = defaultdict(list); noobj = []
        for k in ids:
            m = lab == k; t = gl[m]; t = t[(t >= 1) & (t <= N)]
            if t.size: by[int(np.bincount(t).argmax())].append(int(m.sum()))
            else: noobj.append(int(m.sum()))
        a = A[(g, name)]; a["場"] += 1; a["實例"] += len(ids)
        for o in range(1, N + 1):
            if o in gex: continue
            a["物體"] += 1
            if o in by: a["找到"] += 1
            else: a["沒找到"] += 1; MISS[(g, name)].append(f"{sc}:{i2n[o]}")
        for o, L in by.items():
            if o in gex: continue
            L = sorted(L, reverse=True); a["過切實例"] += len(L) - 1; SZ[(g, name)] += L[1:]
            a["有過切的物體"] += len(L) > 1
        a["無物體實例"] += len(noobj); SZ[(g, name)] += noobj
L = ["# 物體層級:找到/沒找到/多出來的實例(GT 長框多數決對應)\n", f"- 產生:`srp/stage5_gnn/eval_mk/eval_object_level.py`,{datetime.now().isoformat(timespec='seconds')};{len(scenes)} 場;GEX 物體不計。\n",
     "| 組 | 版本 | 場 | GT 物體 | 找到 | 沒找到 | 沒找到比例 | 有過切的物體 | 過切實例 | 無物體實例 | 多出實例合計 | 多出實例大小 中位/最大(voxel) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    for name, _, _ in V:
        a = A[(g, name)]; s = SZ[(g, name)]
        L.append(f"| {g} | {name} | {a['場']} | {a['物體']} | {a['找到']} | {a['沒找到']} | {a['沒找到']/a['物體']:.4f} | {a['有過切的物體']} | {a['過切實例']} | {a['無物體實例']} | "
                 f"{a['過切實例']+a['無物體實例']} | {int(np.median(s)) if s else 0} / {max(s) if s else 0} |")
(H / os.environ.get("OUT_MD", "RESULT_object_level.md")).write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
json.dump({f"{g}|{n}": v for (g, n), v in MISS.items()}, open(H / "object_level_missing.json", "w"), ensure_ascii=False, indent=0)
