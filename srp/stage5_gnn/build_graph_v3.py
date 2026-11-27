#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_graph_v3.py — 合併 GNN v3 的圖(DESIGN_merge_gnn_v3_20261127.md §9 步驟 1)。每場一個 npz。

★ 新檔(2026-11-27,使用者確認規格)。唯讀上游,只寫 data/eval/gnn_graph_v3/<場>.npz;不覆蓋(已存在 → 略過,FORCE=1 重做)。
拿什麼:
  hull        data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz(surface、occupancy)
  群          data/eval/srp_hull_semclusterMKks_r640f16_am1_<g>/<場>/instances.npz(labels;合併前)
  CLIP 索引   data/eval/srp_voxel_clipidx_am1/<場>/clipidx.npz(e_v/e_p/e_m/e_first/e_feat_ok;表面 voxel 順序 = np.nonzero(surface))
  CLIP 特徵   data/eval/mobilesamv2_fast/<場>/<視角>/clip_donut_feats.npy(列 = sorted(masks/mask_*.png) = e_m)
  標籤        data/eval/srp_hull_gtbboxgrow_am1/<場>/instances.npz
做什麼:
  節點 = 群。n_xyz = 群表面 voxel 相對群質心座標(單位 voxel);n_size = log(voxel 數);n_diam = 最遠兩 voxel 距離(voxel);
    n_clip = 群內 voxel 的 clipidx 條目(e_first>0 且 e_feat_ok)之遮罩特徵,先 L2 正規化,依 e_first 像素數加權平均,再 L2 正規化
    (UnScene3D 式平均,使用者 11-27 選);沒有條目 → 零向量、n_clip_ok=0。
  邊 = 沿 hull 表面的 Voronoi 相鄰(與 eval_mk/diag_voronoi_graph.py 同一分區與平手規則:grey_dilation max)。
  邊特徵 9 維(對稱):|質心位移| x,y,z(voxel)、兩群 voxel 最短距離(voxel)、
    |log 比| 長度 λ1、面積 λ1λ2、體積 λ1λ2λ3、voxel 數(SPG §3.2/Table 1;λ = 群 voxel 座標共變異數特徵值 + 1/12,
    1/12 = 單一 voxel 立方體內均勻分布的每軸變異數,避免 1 voxel 群 λ=0 → log 無限大;此 +1/12 是本檔的選擇)、CLIP cosine。
  標籤 e_y:兩群長框多數決物體相同 1 / 不同 0;任一群無物體 −1;任一群為 GEX 物體 −2(−1/−2 不進損失,推論照樣打分)。
一致性(raise):群 voxel 必在表面;clipidx n_surf 與 hull 相符;每視角特徵列數 = 遮罩檔數;特徵無 NaN/inf。
用法:./build_graph_v3.py <場...>
"""
import json, os, re, sys
from datetime import datetime
from itertools import product
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial import QhullError
REPO = Path(__file__).resolve().parents[2]; EVAL = REPO / "data" / "eval"
OUT = EVAL / "gnn_graph_v3"
HULL = "srp_hull_mv2_v12_am1"; BASE = "srp_hull_semclusterMKks_r640f16_am1_{g}"; CLIP = "srp_voxel_clipidx_am1"
SAM = "mobilesamv2_fast"; GT = "srp_hull_gtbboxgrow_am1"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
ST = ndimage.generate_binary_structure(3, 3)
OFF = [o for o in product((-1, 0, 1), repeat=3) if o > (0, 0, 0)]
EPS_VAR = 1.0 / 12.0


def diameter(idx):
    """最遠兩點距離(精確):點多時只在凸包頂點間算(最遠點對必為凸包頂點)。"""
    if len(idx) < 2:
        return 0.0
    pts = idx
    if len(idx) > 500:
        try:
            pts = idx[ConvexHull(idx).vertices]
        except QhullError:
            pts = idx
    best = 0.0
    for s0 in range(0, len(pts), 1000):
        best = max(best, float(np.max(np.linalg.norm(pts[s0:s0 + 1000, None] - pts[None], axis=2))))
    return best


def voronoi_edges(lab, surf):
    reg = lab.copy()
    while True:
        grow = ndimage.grey_dilation(reg, footprint=ST)
        new = surf & (reg == 0) & (grow > 0)
        if not new.any():
            break
        reg[new] = grow[new]
    E = set(); sh = reg.shape
    for dx, dy, dz in OFF:
        a = reg[max(-dx, 0):sh[0] - max(dx, 0), max(-dy, 0):sh[1] - max(dy, 0), max(-dz, 0):sh[2] - max(dz, 0)]
        b = reg[max(dx, 0):, max(dy, 0):, max(dz, 0):][:a.shape[0], :a.shape[1], :a.shape[2]]
        m = (a > 0) & (b > 0) & (a != b)
        E |= set(zip(np.minimum(a[m], b[m]).tolist(), np.maximum(a[m], b[m]).tolist()))
    return sorted(E)


def process(sc):
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    lab = np.load(EVAL / BASE.format(g=g) / sc / "instances.npz")["labels"].astype(np.int32)
    hz = np.load(EVAL / HULL / sc / "hull.npz"); surf = hz["surface"].astype(bool) & hz["occupancy"].astype(bool)
    if ((lab > 0) & ~surf).any():
        raise ValueError(f"{sc}: 群 voxel 不在表面")
    svox = np.array(np.nonzero(hz["surface"])).T
    cz = np.load(EVAL / CLIP / sc / "clipidx.npz")
    if int(cz["n_surf"]) != len(svox):
        raise ValueError(f"{sc}: clipidx n_surf 不符")
    views = [str(v) for v in cz["views"]]
    feats = []
    for vw in views:
        f = np.load(EVAL / SAM / sc / vw / "clip_donut_feats.npy").astype(np.float64)
        nm = len(list((EVAL / SAM / sc / vw / "masks").glob("mask_*.png")))
        if len(f) != nm:
            raise ValueError(f"{sc} {vw}: 特徵列數 {len(f)} != 遮罩數 {nm}")
        nr = np.linalg.norm(f, axis=1, keepdims=True); feats.append(np.where(nr > 0, f / np.maximum(nr, 1e-12), 0.0))
    ok = (cz["e_first"] > 0) & cz["e_feat_ok"]
    ev, ep, em, ew = cz["e_v"][ok], cz["e_p"][ok], cz["e_m"][ok], cz["e_first"][ok].astype(np.float64)
    plab = lab[tuple(svox[ep].T)]                       # 每筆條目所屬的群
    gids = [int(k) for k in np.unique(lab[lab > 0])]
    gz = np.load(EVAL / GT / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gl = gz["labels"]
    n_xyz, n_ptr, n_size, n_diam, n_clip, n_cok, n_cen, lam, obj = [], [0], [], [], [], [], [], [], []
    vox_of = {}
    for k in gids:
        idx = np.argwhere(lab == k).astype(np.float64); vox_of[k] = idx
        cen = idx.mean(0); n_cen.append(cen); n_xyz.append((idx - cen).astype(np.float16)); n_ptr.append(n_ptr[-1] + len(idx))
        n_size.append(np.log(len(idx)))
        n_diam.append(diameter(idx))
        c = np.cov(idx.T) if len(idx) > 1 else np.zeros((3, 3))
        lam.append(np.sort(np.linalg.eigvalsh(c))[::-1] + EPS_VAR)
        sel = plab == k
        if sel.any():
            v = np.zeros(512)
            for vv, mm, ww in zip(ev[sel], em[sel], ew[sel]):
                v += ww * feats[int(vv)][int(mm)]
            nv = np.linalg.norm(v); n_clip.append(v / nv if nv > 0 else v); n_cok.append(int(nv > 0))
        else:
            n_clip.append(np.zeros(512)); n_cok.append(0)
        t = gl[lab == k]; t = t[(t >= 1) & (t <= N)]
        obj.append(i2n[int(np.bincount(t).argmax())] if t.size else None)
    g2i = {k: i for i, k in enumerate(gids)}
    E = voronoi_edges(lab, surf)
    trees = {}
    e_src, e_dst, e_f, e_y = [], [], [], []
    for x, y in E:
        i, j = g2i[x], g2i[y]
        if x not in trees: trees[x] = cKDTree(vox_of[x])
        dmin = float(trees[x].query(vox_of[y], k=1)[0].min())
        li, lj = lam[i], lam[j]
        shp = [abs(np.log(li[0] / lj[0])), abs(np.log((li[0] * li[1]) / (lj[0] * lj[1]))),
               abs(np.log(li.prod() / lj.prod())), abs(n_size[i] - n_size[j])]
        cos = float(np.dot(n_clip[i], n_clip[j])) if (n_cok[i] and n_cok[j]) else 0.0
        e_f.append([*np.abs(n_cen[i] - n_cen[j]), dmin, *shp, cos])
        ox, oy = obj[i], obj[j]
        if ox is None or oy is None: yy = -1
        elif ox.split("_", 1)[-1] in GEX or oy.split("_", 1)[-1] in GEX: yy = -2
        else: yy = int(ox == oy)
        e_src.append(i); e_dst.append(j); e_y.append(yy)
    d = dict(n_gid=np.array(gids, np.int32), n_xyz=np.vstack(n_xyz) if n_xyz else np.zeros((0, 3), np.float16), n_ptr=np.array(n_ptr, np.int64),
             n_scalar=np.stack([n_size, n_diam], 1).astype(np.float32) if gids else np.zeros((0, 2), np.float32),
             n_clip=np.array(n_clip, np.float32).reshape(-1, 512), n_clip_ok=np.array(n_cok, np.int8),
             e_src=np.array(e_src, np.int64), e_dst=np.array(e_dst, np.int64), e_feat=np.array(e_f, np.float32).reshape(-1, 9),
             e_y=np.array(e_y, np.int8))
    for k_, v_ in d.items():
        if v_.dtype.kind == "f" and not np.isfinite(v_.astype(np.float64)).all():
            raise ValueError(f"{sc}: {k_} 有 NaN/inf")
    meta = dict(script="build_graph_v3.py", when=datetime.now().isoformat(timespec="seconds"), hull=HULL, base=BASE.format(g=g), clipidx=CLIP,
                sam=SAM, gt=GT, edges="Voronoi 沿表面(grey_dilation max 平手)", n_nodes=len(gids), n_edges=len(E),
                e_feat="|dcx|,|dcy|,|dcz|,dmin,|log λ1比|,|log λ1λ2比|,|log λ1λ2λ3比|,|log 數比|,clip_cos", eps_var=EPS_VAR,
                clip="遮罩特徵 L2 正規化 → e_first 像素加權平均 → L2 正規化", y="1 同物體/0 不同/-1 無物體/-2 GEX")
    np.savez_compressed(OUT / f"{sc}.npz", **d, build_meta=json.dumps(meta, ensure_ascii=False))
    return len(gids), len(E)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for sc in sys.argv[1:]:
        if (OUT / f"{sc}.npz").is_file() and os.environ.get("FORCE") != "1":
            continue
        n, e = process(sc); print(sc, n, e, flush=True)


if __name__ == "__main__":
    main()
