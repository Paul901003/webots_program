#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_fragment_edge_features.py — 碎片沒被併的邊(該併但分數 ≤0.9)vs 一般該併高分邊 vs 不該併邊:邊特徵分布比較。

★ 新檔(2026-11-27,使用者同意查兩個推測:CLIP 相似度低?尺寸比極端?)。唯讀;寫本目錄 RESULT_fragment_edge_features.md。
三組邊(全部 4,350 場,標籤/分數 = pair_score_v3_pbn_lr1e4_*.csv,特徵 = data/eval/gnn_graph_v3/<場>.npz 的 e_feat,未標準化原值):
  碎片邊   = 碎片(同物體非最大實例,定義同 diag_fragment_edges.py)的群 ↔ 該物體主實例的群,標籤「該併」且分數 ≤0.9
  該併高分 = 其餘「該併」且分數 > 0.9 的邊
  不該併   = 標籤「不該併」的邊
特徵:CLIP cosine(兩端都有 CLIP 才算,否則記為無 CLIP)、|log voxel 數比|、最短距離(voxel)、|log λ1 比|;另列兩端較小那群的 voxel 數。
"""
import csv, json, re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"; S2 = R / "srp" / "stage2_instances"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
P = defaultdict(dict)
for g in ("stkb", "occb", "nb"):
    for r in csv.DictReader(open(S2 / f"pair_score_v3_pbn_lr1e4_{g}.csv")):
        x, y = int(r["gid_x"]), int(r["gid_y"]); P[r["scene"]][(min(x, y), max(x, y))] = (float(r["prob"]), int(r["same_obj"]))
F = {k: defaultdict(list) for k in ("碎片邊", "該併高分", "不該併")}
for sc in (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split():
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    post = np.load(EV / f"srp_hull_divB_t101_v3p9_{g}" / sc / "instances.npz")["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gl = gz["labels"]
    comp = defaultdict(set)
    for b in np.unique(base[base > 0]):
        comp[int(np.unique(post[base == b])[0])].add(int(b))
    by = defaultdict(list)
    for k in comp:
        m = post == k; t = gl[m]; t = t[(t >= 1) & (t <= N)]
        if t.size: by[int(np.bincount(t).argmax())].append((int(m.sum()), k))
    frag_keys = set()
    for o, L in by.items():
        if i2n[o].split("_", 1)[-1] in GEX or len(L) < 2: continue
        L.sort(reverse=True); mg = comp[L[0][1]]
        for _, k in L[1:]:
            for a in comp[k]:
                for b in mg:
                    e = (min(a, b), max(a, b))
                    if e in P[sc] and P[sc][e][1] == 1 and P[sc][e][0] <= 0.9: frag_keys.add(e)
    z = np.load(EV / "gnn_graph_v3" / f"{sc}.npz"); gid = z["n_gid"]; ef = z["e_feat"]; ok = z["n_clip_ok"]; nsz = np.exp(z["n_scalar"][:, 0])
    for j, (s, d) in enumerate(zip(z["e_src"], z["e_dst"])):
        e = (int(min(gid[s], gid[d])), int(max(gid[s], gid[d])))
        pr, y = P[sc][e]
        if y not in (0, 1): continue
        grp = "碎片邊" if e in frag_keys else ("不該併" if y == 0 else ("該併高分" if pr > 0.9 else None))
        if grp is None: continue
        f = F[grp]; f["clip"].append(ef[j, 8] if (ok[s] and ok[d]) else np.nan); f["nratio"].append(ef[j, 7]); f["dmin"].append(ef[j, 3])
        f["l1"].append(ef[j, 4]); f["minsz"].append(min(nsz[s], nsz[d]))
q = lambda a: (f"{np.nanpercentile(a,10):.2f} / {np.nanmedian(a):.2f} / {np.nanpercentile(a,90):.2f}" if np.isfinite(a).any() else "—")
L = ["# 碎片邊 vs 該併高分 vs 不該併:邊特徵分布\n", f"- 產生:`srp/stage5_gnn/eval_mk/diag_fragment_edge_features.py`,{datetime.now().isoformat(timespec='seconds')};4,350 場;值為 p10 / 中位 / p90(未標準化原值)。\n",
     "| 邊組 | 邊數 | CLIP cosine | 無 CLIP 的邊 | \\|log voxel 數比\\| | 最短距離(voxel) | \\|log λ1 比\\| | 較小那群 voxel 數 |", "|---|---|---|---|---|---|---|---|"]
for k in ("碎片邊", "該併高分", "不該併"):
    f = {a: np.array(b, float) for a, b in F[k].items()}
    L.append(f"| {k} | {len(f['clip'])} | {q(f['clip'])} | {int(np.isnan(f['clip']).sum())} | {q(f['nratio'])} | {q(f['dmin'])} | {q(f['l1'])} | {q(f['minsz'])} |")
(H / "RESULT_fragment_edge_features.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
