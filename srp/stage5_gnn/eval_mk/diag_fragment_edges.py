#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_fragment_edges.py — v3 合併後留下的碎片實例:它和自己物體主實例之間的邊分數是多少、為什麼沒併。

★ 新檔(2026-11-27,使用者:「先查碎片的邊分數」)。唯讀;寫本目錄 RESULT_fragment_edges.md + fragment_edges.csv。
定義(與 eval_object_level.py 相同的對應):合併後實例(srp_hull_divB_t101_v3p9_<g>)→ 物體 = GT 長框標籤 1..N 多數決。
  主實例 = 該物體 voxel 最多的實例;碎片 = 同物體的其餘實例(過切)。對不到物體的實例另計,不在此分析。GEX 物體不計。
每個碎片:由哪些合併前群組成(srp_hull_semclusterMKks_r640f16_am1_<g>),
  這些群與主實例的群之間的 Voronoi 邊(pair_score_v3_pbn_lr1e4_<g>.csv = 合併時用的分數與標籤)→ 最高分數、邊數、標籤。
分類:
  A 沒有任何邊直連主實例(網路沒有機會直接併;另記是否有邊連到其他實例)
  B 有直連主實例的邊,最高分數 ≤ 0.9(合併門檻 PROB_THR 0.9 沒過)
  C 有直連主實例的邊,最高分數 > 0.9 卻沒併(應不會發生,若有代表合併守衛擋下)
"""
import csv, json, re
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"; S2 = R / "srp" / "stage2_instances"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
P = defaultdict(dict)
for g in ("stkb", "occb", "nb"):
    for r in csv.DictReader(open(S2 / f"pair_score_v3_pbn_lr1e4_{g}.csv")):
        x, y = int(r["gid_x"]), int(r["gid_y"]); P[r["scene"]][(min(x, y), max(x, y))] = (float(r["prob"]), int(r["same_obj"]))
rows = []
for sc in (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split():
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    post = np.load(EV / f"srp_hull_divB_t101_v3p9_{g}" / sc / "instances.npz")["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gl = gz["labels"]
    comp = defaultdict(set)                                  # 合併後實例 → 合併前群
    for b in np.unique(base[base > 0]):
        p = np.unique(post[base == b])
        if len(p) != 1:
            raise AssertionError(f"{sc}: 合併前群 {b} 分到多個實例 {p}")
        comp[int(p[0])].add(int(b))
    by = defaultdict(list)
    for k in comp:
        m = post == k; t = gl[m]; t = t[(t >= 1) & (t <= N)]
        if t.size:
            by[int(np.bincount(t).argmax())].append((int(m.sum()), k))
    E = P.get(sc, {})
    for o, L in by.items():
        if i2n[o].split("_", 1)[-1] in GEX or len(L) < 2:
            continue
        L.sort(reverse=True); main = L[0][1]; mg = comp[main]
        for n, k in L[1:]:
            fg = comp[k]
            direct = [(E[(min(a, b), max(a, b))]) for a in fg for b in mg if (min(a, b), max(a, b)) in E]
            other = [e for e in E if (e[0] in fg) != (e[1] in fg)]
            if not direct:
                cat = "A"
            else:
                pm = max(d[0] for d in direct); cat = "B" if pm <= 0.9 else "C"
            rows.append(dict(scene=sc, group=g, obj=i2n[o], frag_inst=k, frag_vox=n, n_groups=len(fg), n_direct=len(direct),
                             max_prob=(round(max(d[0] for d in direct), 4) if direct else ""), labels=";".join(str(d[1]) for d in direct),
                             n_edges_any=len(other), cat=cat))
with open(H / "fragment_edges.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
L = ["# v3 碎片實例的邊分數(合併門檻 0.9)\n", f"- 產生:`srp/stage5_gnn/eval_mk/diag_fragment_edges.py`,{datetime.now().isoformat(timespec='seconds')};4,350 場;逐碎片明細 `fragment_edges.csv`。",
     "- 碎片 = 同一物體(GT 長框多數決)的非最大實例;對不到物體的實例不在此;GEX 不計。分數/標籤 = 合併時用的 pair_score_v3_pbn_lr1e4_*.csv。\n",
     "| 組 | 碎片 | A 沒有邊直連主實例 | A 中:連其他實例都沒有 | B 有直連邊、最高分 ≤0.9 | B 最高分 中位 | B 最高分 p10 | B 中直連邊標籤含「該併」 | C 最高分 >0.9 未併 | 碎片 voxel 中位 |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb", "全部"):
    S = [r for r in rows if g == "全部" or r["group"] == g]
    if not S: continue
    A = [r for r in S if r["cat"] == "A"]; B = [r for r in S if r["cat"] == "B"]; C = [r for r in S if r["cat"] == "C"]
    bp = np.array([r["max_prob"] for r in B]) if B else np.array([np.nan])
    L.append(f"| {g} | {len(S)} | {len(A)} | {sum(r['n_edges_any'] == 0 for r in A)} | {len(B)} | {np.nanmedian(bp):.3f} | {np.nanpercentile(bp, 10):.3f} | "
             f"{sum('1' in r['labels'].split(';') for r in B)} | {len(C)} | {int(np.median([r['frag_vox'] for r in S]))} |")
(H / "RESULT_fragment_edges.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
