#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_comask_signal.py — 「共同遮罩重疊」訊號對 v3/v4 Voronoi 候選邊的分離力(只量,不訓練)。

★ 新檔(2026-11-28,使用者同意規格)。唯讀;寫本目錄 RESULT_comask_signal.md + comask_edges.csv。
參考:SAM-guided Graph Cut(Guo et al. ECCV 2024)§3.2 邊權重 w_i = max(|A∩B|/|A|, |A∩B|/|B|)(A、B = 兩個 superpoint 各自提示 SAM 的遮罩)。
★ 我們沒有提示遮罩,改寫成(非論文原式):
  每視角 i:P_u、P_v = 群 u、v 在該視角 z-buffer 最前(完整實心 occupancy 遮擋,同語意分群)的像素;
  w_i = max over 遮罩 m of min(|P_u∩m|/|P_u|, |P_v∩m|/|P_v|)  —「有沒有一張遮罩同時蓋住兩群的大部分」。
  只計 P_u、P_v 都非空的視角(共同可見);輸出 n_cv、w 平均、w 最小。
遮罩:mobilesamv2_fast 的 kept_object_masks(原始全圖遮罩,不挖甜甜圈),去掉手臂/夾爪遮罩(≥0.5 落在 srp_arm_masks,同語意分群)。
群 = srp_hull_semclusterMKks_r640f16_am1_{g} labels;hull = srp_hull_mv2_v12_am1;邊/標籤 = data/eval/gnn_graph_v3。
碎片邊:定義同 diag_fragment_edges.py(v3 p0.9 合併後,同物體非最大實例的群 ↔ 該物體最大實例的群 的直接邊)。
用法:diag_comask_signal.py [--scenes FILE] [--limit N] [--dump K](--dump 印前 K 條邊各視角 w_i)
"""
import argparse, csv, json, re, sys, time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np, cv2
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"
sys.path[:0] = [str(R / "srp" / "io"), str(R / "srp" / "stage2_instances")]
import camera as cam, masks as MK, viewpoints as VP   # noqa: E402
import cg_associate as CG                              # noqa: E402
CAP = R / "data" / "captures_fast"; SAM = EV / "mobilesamv2_fast"; ARM = EV / "srp_arm_masks"; HULL = EV / "srp_hull_mv2_v12_am1"
GRAPH = EV / "gnn_graph_v3"; WANT = set(VP.selected_view_names(12)); ARM_THR = 0.5


def frag_edges(sc, g, base):
    """回傳 {(a,b)} 碎片直接邊(a<b),定義同 diag_fragment_edges.py。"""
    post = np.load(EV / f"srp_hull_divB_t101_v3p9_{g}" / sc / "instances.npz")["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); N = len(json.loads(str(gz["build_meta"]))["labelmap"]); gl = gz["labels"]
    comp = defaultdict(set)
    for b in np.unique(base[base > 0]):
        p = np.unique(post[base == b])
        if len(p) != 1: raise AssertionError(f"{sc}: 群 {b} 分到多個實例 {p}")
        comp[int(p[0])].add(int(b))
    by = defaultdict(list)
    for k in comp:
        t = gl[post == k]; t = t[(t >= 1) & (t <= N)]
        if t.size: by[int(np.bincount(t).argmax())].append((int((post == k).sum()), k))
    out = set()
    for L in by.values():
        if len(L) < 2: continue
        L.sort(reverse=True); mg = comp[L[0][1]]
        for _, k in L[1:]:
            for a in comp[k]:
                for b in mg: out.add((min(a, b), max(a, b)))
    return out


def scene(sc, dump=0):
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    z = np.load(HULL / sc / "hull.npz"); occ = z["occupancy"]; gm = z["grid_min"]; vs = float(z["voxel_size"])
    if occ.shape != base.shape: raise AssertionError(f"{sc}: hull {occ.shape} != 群 {base.shape}")
    ov = np.array(np.nonzero(occ)).T; oP = gm + (ov + 0.5) * vs; olab = base[tuple(ov.T)]
    G = np.load(GRAPH / f"{sc}.npz"); gid = G["n_gid"]; es, ed, ey = G["e_src"], G["e_dst"], G["e_y"]
    pairs = [(int(gid[a]), int(gid[b])) for a, b in zip(es, ed)]
    if set(int(x) for x in gid) - set(int(x) for x in np.unique(base[base > 0])):
        raise AssertionError(f"{sc}: graph 群號不在 instances 裡")
    W = defaultdict(list)                                  # 邊序號 → 各共同可见視角 w_i
    nview = 0
    for vd in sorted((SAM / sc).glob("view_*")):
        if vd.name not in WANT: continue
        pf = CAP / f"multi_{sc.split('_')[0]}" / sc / f"{vd.name}_pose.json"
        if not pf.is_file(): continue
        km = MK.kept_object_masks(vd); ms = [m for m, _ in km]
        ap = ARM / sc / f"{vd.name}_arm.png"
        if ap.is_file() and ms:
            arm = cv2.imread(str(ap), 0) > 127
            ms = [m for m in ms if (m & arm).sum() / max(int(m.sum()), 1) < ARM_THR]
        if not ms: continue
        Hh, Ww = ms[0].shape; C, Rb = cam.load_pose(pf)
        va = CG.zbuffer_visible(oP, C, Rb, Ww, Hh, vs)
        pix = np.zeros(Hh * Ww, np.int32); m = va >= 0; pix[m] = olab[va[m]]
        nview += 1
        Mstack = np.stack([mm.reshape(-1) for mm in ms])     # (nm, HW) bool
        cache = {}
        def frac(u):                                         # 群 u 像素在各遮罩的比例
            if u not in cache:
                idx = np.nonzero(pix == u)[0]
                cache[u] = None if idx.size == 0 else Mstack[:, idx].mean(1)
            return cache[u]
        for ei, (u, v) in enumerate(pairs):
            fu, fv = frac(u), frac(v)
            if fu is None or fv is None: continue
            W[ei].append(float(np.minimum(fu, fv).max()))
    if nview != 12: raise AssertionError(f"{sc}: 只有 {nview} 個視角(應 12)")
    fe = frag_edges(sc, g, base)
    rows = []
    for ei, (u, v) in enumerate(pairs):
        w = W.get(ei, [])
        rows.append(dict(scene=sc, group=g, u=u, v=v, y=int(ey[ei]), frag=int((min(u, v), max(u, v)) in fe), clip_cos=float(G["e_feat"][ei, 8]),
                         n_cv=len(w), w_mean=(np.mean(w) if w else ""), w_min=(np.min(w) if w else "")))
        if ei < dump: print(sc, u, v, "y", int(ey[ei]), "w_i", [round(x, 3) for x in w])
    return rows


def auc(pos, neg):
    if not pos or not neg: return float("nan")
    a = np.concatenate([pos, neg]); r = a.argsort().argsort() + 1.0
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scenes", default=str(R / "srp/stage5_gnn/scenes_mk_4350.txt"))
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--dump", type=int, default=0); ap.add_argument("--out-tag", default="")
    a = ap.parse_args()
    S = Path(a.scenes).read_text().split()
    if a.limit: S = S[:a.limit]
    t0 = time.time(); rows = []
    for i, sc in enumerate(S):
        rows += scene(sc, a.dump)
        if i % 200 == 0: print(f"{i}/{len(S)} {time.time()-t0:.0f}s", flush=True)
    sec = time.time() - t0
    ne = sum(len(np.load(GRAPH / f"{sc}.npz")["e_y"]) for sc in S)
    if len(rows) != ne: raise AssertionError(f"邊數 {len(rows)} != graph {ne}")
    out = H / f"comask_edges{a.out_tag}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = ["# 共同遮罩重疊訊號的分離力(Voronoi 候選邊,OOF 無關、純訊號)\n",
         f"- 產生:`srp/stage5_gnn/eval_mk/diag_comask_signal.py`,{datetime.now().isoformat(timespec='seconds')};{len(S)} 場、{len(rows)} 條邊;耗時 {sec/60:.1f} 分;逐邊 `{out.name}`。",
         "- w_i = max_m min(|P_u∩m|/|P_u|, |P_v∩m|/|P_v|)(**我改寫的定義,不是 SAM-guided Graph Cut 原式**);P = z-buffer 最前像素;只計共同可見視角。",
         "- AUC:正例 = 該併(y=1)、負例 = 不該併(y=0);AUC 越接近 1 越能分;n_cv=0 的邊沒有 w,AUC 只算 n_cv≥1。\n",
         "| 組 | 子集 | 邊(y∈{0,1}) | 該併 | 不該併 | n_cv=0 的邊 | AUC w 平均 | AUC w 最小 | AUC CLIP cosine(同一批邊) |", "|---|---|---|---|---|---|---|---|---|"]
    for g in ("stkb", "occb", "nb"):
        for sub, f in (("全部邊", lambda r: True), ("碎片直接邊", lambda r: r["frag"] == 1)):
            X = [r for r in rows if r["group"] == g and r["y"] in (0, 1) and f(r)]
            Xv = [r for r in X if r["n_cv"] > 0]
            def A(k): return auc([r[k] for r in Xv if r["y"] == 1], [r[k] for r in Xv if r["y"] == 0])
            L.append(f"| {g} | {sub} | {len(X)} | {sum(r['y']==1 for r in X)} | {sum(r['y']==0 for r in X)} | {len(X)-len(Xv)} | {A('w_mean'):.4f} | {A('w_min'):.4f} | {A('clip_cos'):.4f} |")
    md = H / f"RESULT_comask_signal{a.out_tag}.md"; md.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
