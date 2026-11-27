#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_pred_bbox.py — 預測長框(srp_hull_predbboxgrow_v3p9_*)vs 長框前預測實例(srp_hull_divB_t101_v3p9_*),對照 GT 長框標籤。

★ 新檔(2026-11-27;SPEC_pred_bbox_grow_20261127.md §3)。唯讀;寫本目錄 RESULT_pred_bbox_<tag>.md。
真值 srp_hull_gtbboxgrow_am1(重疊/邊界當 0)。範圍:全部 occupancy(含內部)、表面、可見。指標 stack_leak_nosep.label_stats 四分帳;GEX 不計。
預測長框的「重疊 N+1 / 邊界 N+2」當作沒群號(0)。另列每組:預測框涵蓋的 occupancy 比例、重疊/邊界 voxel 數。
用法:./eval_pred_bbox.py <場景清單> <tag>
"""
import json, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; EVAL = REPO / "data" / "eval"
sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); import stack_leak_nosep as SL   # noqa: E402
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
scenes = Path(sys.argv[1]).read_text().split(); tag = sys.argv[2]
A = defaultdict(lambda: defaultdict(list)); C = defaultdict(lambda: defaultdict(int))
for sc in scenes:
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    gz = np.load(EVAL / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gex = {k for k, v in i2n.items() if v.split("_", 1)[-1] in GEX}; gall = gz["labels"].astype(np.int32)
    hz = np.load(EVAL / "srp_hull_mv2_v12_am1" / sc / "hull.npz"); occ = hz["occupancy"].astype(bool); surf = hz["surface"].astype(bool) & occ
    vox = np.array(np.nonzero(hz["surface"])).T; cz = np.load(EVAL / "srp_voxel_clipidx_am1" / sc / "clipidx.npz")
    vis = np.zeros_like(surf); vis[tuple(vox[np.unique(cz["e_p"][(cz["e_first"] > 0) & cz["e_feat_ok"]])].T)] = True
    pz = np.load(EVAL / f"srp_hull_predbboxgrow_v3p9_{g}" / sc / "instances.npz"); pl = pz["labels"].astype(np.int32).copy()
    M = len(json.loads(str(pz["build_meta"]))["labelmap"])
    c = C[g]; c["occ"] += int(occ.sum()); c["covered"] += int(((pl >= 1) & (pl <= M)).sum()); c["overlap"] += int((pl == M + 1).sum()); c["boundary"] += int((pl == M + 2).sum())
    pl[pl > M] = 0
    pre = np.load(EVAL / f"srp_hull_divB_t101_v3p9_{g}" / sc / "instances.npz")["labels"]
    for name, lab in (("長框前(預測實例)", pre), ("長框後", pl)):
        for rng, keep in (("全部occupancy", occ), ("表面", surf), ("可見", vis)):
            t = gall.copy(); t[~keep] = 0; t[(t == N + 1) | (t == N + 2)] = 0
            st = SL.label_stats(t, lab, i2n); a = A[(g, name, rng)]
            for o, p in st["per"].items():
                if o in gex: continue
                a["lc"].append(p["largest_correct_frac"]); a["fr"].append(p["fragment_frac"]); a["lk"].append(p["leak_frac"]); a["un"].append(p["unassigned_frac"]); a["w"].append(p["tot"])
L = [f"# 預測長框 vs 長框前({tag})\n", f"- 產生:`srp/stage5_gnn/eval_mk/eval_pred_bbox.py`,{datetime.now().isoformat(timespec='seconds')};{len(scenes)} 場。",
     "- 真值 srp_hull_gtbboxgrow_am1;指標 stack_leak_nosep.label_stats;GEX 不計;預測框的重疊/邊界當沒群號。\n",
     "| 組 | 版本 | 範圍 | 物體 | 最大正確群 中位 | 平均 | 依物體 voxel 加權 | 碎片 平均 | 洩漏 平均 | 沒群號 平均 |", "|---|---|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    for rng in ("全部occupancy", "表面", "可見"):
        for name in ("長框前(預測實例)", "長框後"):
            a = A[(g, name, rng)]
            if not a["lc"]: continue
            lc = np.array(a["lc"]); w = np.array(a["w"])
            L.append(f"| {g} | {name} | {rng} | {len(lc)} | {np.median(lc):.3f} | {lc.mean():.3f} | {(lc*w).sum()/max(w.sum(),1):.3f} | {np.mean(a['fr']):.3f} | {np.mean(a['lk']):.3f} | {np.mean(a['un']):.3f} |")
L += ["\n| 組 | occupancy voxel | 被預測框涵蓋(唯一框) | 比例 | 重疊 | 邊界 |", "|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    c = C[g]
    if c["occ"]: L.append(f"| {g} | {c['occ']} | {c['covered']} | {c['covered']/c['occ']:.3f} | {c['overlap']} | {c['boundary']} |")
(HERE / f"RESULT_pred_bbox_{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
