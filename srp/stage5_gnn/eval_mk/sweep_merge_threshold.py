#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""sweep_merge_threshold.py — 合併門檻 p 對物體層級的影響:v3 vs v4,同一批 OOF 分數重新 union-find。

★ 新檔(2026-11-27,使用者:「換閾值呢?」)。只做計算,不訓練;寫本目錄 RESULT_merge_threshold.md。
合併:分數 > p 的邊 union-find。merge_gbm_guard 的守衛在 θ=1.01 時沒有任何群是「完整」(div ≤ 1),
  守衛不擋任何合併 → 等價於純 union-find(先以 p=0.9 對照既有 srp_hull_divB_t101_{v3p9,v4p9}_* 的物體層級數字,不一致就 raise)。
物體層級定義同 eval_object_level.py:實例 → 物體 = 實例 voxel 在 GT 長框標籤 1..N 的多數決;沒找到 = 無實例對到;
  多出 = 同物體的第 2 個以後實例 + 無物體實例。用合併前群的長框標籤計數加總,不重建 voxel 陣列。
"""
import csv, json, re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"; S2 = R / "srp" / "stage2_instances"
PS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
MODELS = {"v3": "pair_score_v3_pbn_lr1e4_{g}.csv", "v4": "pair_score_v4_pbn_lr1e4_{g}.csv"}
import os
for _m in os.environ.get("EXTRA_MODELS", "").split(","):   # opt-in(2026-11-27):例 v4L3,v4L5 → pair_score_<m>_pbn_lr1e4_<g>.csv
    if ":" in _m: _n, _f = _m.split(":", 1); MODELS[_n] = f"pair_score_{_f}_{{g}}.csv"   # 名稱:檔名前綴(例 v4LN:v4LN_lr1e4)
    elif _m: MODELS[_m] = f"pair_score_{_m}_pbn_lr1e4_{{g}}.csv"
SC = {m: defaultdict(dict) for m in MODELS}
for m, f in MODELS.items():
    for g in ("stkb", "occb", "nb"):
        for r in csv.DictReader(open(S2 / f.format(g=g))):
            SC[m][r["scene"]][(int(r["gid_x"]), int(r["gid_y"]))] = float(r["prob"])
A = defaultdict(lambda: defaultdict(int))
for sc in (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split():
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); N = len(json.loads(str(gz["build_meta"]))["labelmap"]); gl = gz["labels"]
    m = base > 0; b = base[m]; t = gl[m]; ok = (t >= 1) & (t <= N)
    gids = np.unique(b); cnt = {int(k): np.bincount(t[ok & (b == k)], minlength=N + 1) for k in gids}
    for mname in MODELS:
        E = SC[mname].get(sc, {})
        for p in PS:
            par = {int(k): int(k) for k in gids}
            def f(x):
                while par[x] != x: par[x] = par[par[x]]; x = par[x]
                return x
            for (x, y), pr in E.items():
                if pr > p:
                    rx, ry = f(x), f(y)
                    if rx != ry: par[rx] = ry
            comp = defaultdict(lambda: np.zeros(N + 1, np.int64))
            for k in gids: comp[f(int(k))] += cnt[int(k)]
            by = defaultdict(int); noobj = 0
            for v in comp.values():
                if v[1:].sum() == 0: noobj += 1
                else: by[int(v[1:].argmax()) + 1] += 1
            a = A[(g, mname, p)]
            a["物體"] += N; a["沒找到"] += sum(1 for o in range(1, N + 1) if by.get(o, 0) == 0)
            a["多出"] += sum(c - 1 for c in by.values()) + noobj
CHK = {("stkb", "v3"): 84, ("occb", "v3"): 39, ("nb", "v3"): 7, ("stkb", "v4"): 224, ("occb", "v4"): 41, ("nb", "v4"): 7}
for (g, m), v in CHK.items():
    if A[(g, m, 0.9)]["沒找到"] != v:
        raise AssertionError(f"p=0.9 {g} {m}: 沒找到 {A[(g, m, 0.9)]['沒找到']} != 既有合併結果 {v}")
L = ["# 合併門檻 p 對物體層級的影響(v3 vs v4)\n", f"- 產生:`srp/stage5_gnn/eval_mk/sweep_merge_threshold.py`,{datetime.now().isoformat(timespec='seconds')};4,350 場;p=0.9 已與既有合併結果的物體層級數字核對一致。",
     "- 沒找到 = 沒有實例以該物體為主;多出 = 同物體第 2 個以後實例 + 對不到物體的實例(都是之後場景圖裡多出來的節點)。\n",
     "| 組 | p | " + " | ".join(f"{m} 沒找到 | {m} 多出" for m in MODELS) + " |", "|---|---|" + "---|---|" * len(MODELS)]
for g in ("stkb", "occb", "nb"):
    for p in PS:
        L.append(f"| {g} | {p} | " + " | ".join(f"{A[(g, m, p)]['沒找到']} | {A[(g, m, p)]['多出']}" for m in MODELS) + " |")
(H / os.environ.get("OUT_MD", "RESULT_merge_threshold.md")).write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
