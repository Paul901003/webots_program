#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_fragment_ablation.py — 碎片邊(該併但分數 ≤0.9)的輸入消融:每次只改一項輸入,看 v3 分數怎麼變。

★ 新檔(2026-11-27,使用者:「做輸入消融看看」)。只做推論,不訓練;寫本目錄 RESULT_fragment_ablation.md。
模型:每場用「當初 OOF 預測它的 fold」的 es 權重(ckpt_v3_pbn_lr1e4_fold{i}_es.pt,內含該 fold 的標準化統計);
  fold 分配照 train_v3.py 重建(scenes_mk_4350 排序後 GroupKFold(5))。先斷言基線分數與 OOF 檔一致(|差| ≤ 1e-4)。
碎片邊定義同 diag_fragment_edge_features.py。
改動(各自獨立,E 為全部一起):
  A 該邊 9 維特徵 → 「該併且分數 >0.9」邊的逐維中位數(原值,diag_fragment_edge_features 同一母體)
  B 碎片端節點的 CLIP → 主實例端節點的 CLIP
  C 碎片端節點的 2 純量(log voxel 數、直徑)→ 主實例端節點的值
  D 拿掉兩端節點的其他所有邊(只留這條邊;圖中其他邊不動)
  E A+B+C+D
碎片端 = 屬於碎片實例的那個群;主實例端 = 屬於主實例的那個群。
"""
import csv, json, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"; S2 = R / "srp" / "stage2_instances"
sys.path.insert(0, str(R / "srp" / "stage5_gnn"))
import train_v3 as T          # noqa: E402
from model_v3 import MergeGNN3  # noqa: E402
from sklearn.model_selection import GroupKFold
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
scenes = sorted((R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split())
fold_of = {}
for fi, (tr, te) in enumerate(GroupKFold(n_splits=5).split(np.zeros(len(scenes)), groups=np.array(scenes))):
    for i in te: fold_of[scenes[i]] = fi
nets, nrms = {}, {}
for fi in range(5):
    ck = torch.load(H.parent / f"ckpt_v3_pbn_lr1e4_fold{fi}_es.pt", map_location=T.DEV, weights_only=False)
    n = MergeGNN3(dim=ck["dim"], layers=ck["layers"]).to(T.DEV); n.load_state_dict(ck["state_dict"]); n.eval(); nets[fi] = n; nrms[fi] = ck["norm"]
P = defaultdict(dict)
for g in ("stkb", "occb", "nb"):
    for r in csv.DictReader(open(S2 / f"pair_score_v3_pbn_lr1e4_{g}.csv")):
        x, y = int(r["gid_x"]), int(r["gid_y"]); P[r["scene"]][(min(x, y), max(x, y))] = (float(r["prob"]), int(r["same_obj"]))
# A 用的中位數:該併且 >0.9 的邊
hi = []
for sc in scenes[::10]:
    z = np.load(EV / "gnn_graph_v3" / f"{sc}.npz"); gid = z["n_gid"]
    for j, (s, d) in enumerate(zip(z["e_src"], z["e_dst"])):
        pr, y = P[sc][(int(min(gid[s], gid[d])), int(max(gid[s], gid[d])))]
        if y == 1 and pr > 0.9: hi.append(z["e_feat"][j])
MED = np.median(np.array(hi), 0).astype(np.float32)


def score(d, fi, j):
    with torch.no_grad():
        return float(torch.sigmoid(nets[fi](T.collate([d], nrms[fi])))[j])


res = defaultdict(list); ncheck = 0
for sc in scenes:
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    post = np.load(EV / f"srp_hull_divB_t101_v3p9_{g}" / sc / "instances.npz")["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gl = gz["labels"]
    comp = defaultdict(set)
    for b in np.unique(base[base > 0]): comp[int(np.unique(post[base == b])[0])].add(int(b))
    by = defaultdict(list)
    for k in comp:
        m = post == k; t = gl[m]; t = t[(t >= 1) & (t <= N)]
        if t.size: by[int(np.bincount(t).argmax())].append((int(m.sum()), k))
    pairs = []                                                   # (碎片端群, 主實例端群)
    for o, L in by.items():
        if i2n[o].split("_", 1)[-1] in GEX or len(L) < 2: continue
        L.sort(reverse=True); mg = comp[L[0][1]]
        for _, k in L[1:]:
            for a in comp[k]:
                for b in mg:
                    e = (min(a, b), max(a, b))
                    if e in P[sc] and P[sc][e][1] == 1 and P[sc][e][0] <= 0.9: pairs.append((a, b))
    if not pairs: continue
    d0 = T.load(sc); g2i = {int(x): i for i, x in enumerate(d0["n_gid"])}; fi = fold_of[sc]
    eidx = {(int(min(d0["n_gid"][s], d0["n_gid"][t])), int(max(d0["n_gid"][s], d0["n_gid"][t]))): j for j, (s, t) in enumerate(zip(d0["e_src"], d0["e_dst"]))}
    for a, b in pairs:
        j = eidx[(min(a, b), max(a, b))]; fa, mb = g2i[a], g2i[b]
        s0 = score(d0, fi, j)
        if abs(s0 - P[sc][(min(a, b), max(a, b))][0]) > 1e-4:
            raise AssertionError(f"{sc} {(a,b)}: 基線 {s0} != OOF {P[sc][(min(a, b), max(a, b))][0]}")
        ncheck += 1; res["原始"].append(s0)
        def mod(A=False, B=False, C=False, D=False):
            d = {k: v.copy() for k, v in d0.items()}; jj = j
            if A: d["e_feat"][j] = MED
            if B: d["n_clip"][fa] = d0["n_clip"][mb]
            if C: d["n_scalar"][fa] = d0["n_scalar"][mb]
            if D:
                keep = np.array([(k == j) or not ({int(d0["e_src"][k]), int(d0["e_dst"][k])} & {fa, mb}) for k in range(len(d0["e_y"]))])
                jj = int(np.cumsum(keep)[j] - 1)
                for k in ("e_src", "e_dst", "e_feat", "e_y"): d[k] = d[k][keep]
            return score(d, fi, jj)
        res["A 邊特徵→高分中位"].append(mod(A=True)); res["B 碎片 CLIP→主實例"].append(mod(B=True))
        res["C 碎片大小/直徑→主實例"].append(mod(C=True)); res["D 拿掉兩端其他邊"].append(mod(D=True))
        res["E 全部"].append(mod(True, True, True, True))
L = ["# 碎片邊輸入消融(v3,OOF fold 模型)\n", f"- 產生:`srp/stage5_gnn/eval_mk/diag_fragment_ablation.py`,{datetime.now().isoformat(timespec='seconds')};碎片邊 {ncheck} 條,基線與 OOF 分數逐條一致(≤1e-4)。\n",
     "| 改動 | 邊數 | 分數 p10 | 中位 | p90 | 分數 >0.9 的邊 | 比例 | 中位變化(相對原始) |", "|---|---|---|---|---|---|---|---|"]
s0 = np.array(res["原始"])
for k, v in res.items():
    v = np.array(v)
    L.append(f"| {k} | {len(v)} | {np.percentile(v,10):.3f} | {np.median(v):.3f} | {np.percentile(v,90):.3f} | {int((v>0.9).sum())} | {(v>0.9).mean():.3f} | {np.median(v-s0):+.3f} |")
(H / "RESULT_fragment_ablation.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
