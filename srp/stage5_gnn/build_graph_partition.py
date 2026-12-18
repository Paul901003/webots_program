#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_graph_partition.py — 複製自 build_graph_mvssurf_occ.py(原檔不改),上游換成【新管線】(2026-12-18 使用者同意規格)。
★ 差別只在輸入與群 CLIP 的遮罩來源;節點、邊、9 維邊特徵、Voronoi、標籤規則逐字相同:
  群 = srp_hull_semclsPart_bgonly_am1_<g>;hull = srp_hull_mv2bgonly_v12_am1;修正殼 = srp_hull_mvssurf_bgonlyB_am1;深度 = r640_wsbox;
  純度欄位 owner = srp_hull_meshowner_bgonly_am1;群 CLIP:每視角 mv2bg_partition 的 regions.png(最近鄰縮到深度解析度)內每個深度像素的
  MVS 點落入的群,加上該區域 clip_feats.npy 列(L2 正規化),點數加權平均後 L2 正規化;不擋手臂、不挖洞、不內縮(同分群)。
  邊標籤 e_y 仍取 srp_hull_gtbboxgrow_am1(建在舊 hull,新 hull 多出的 voxel 標 0 不計);推論不使用 e_y,重訓前須在新 hull 重建。
輸出 data/eval/gnn_graph_partition/<場>.npz;已存在 → raise(不覆蓋)。
★ 2026-12-18 加 env opt-in(使用者同意):OUT_DIR、GT_ROOT;重訓版 = OUT_DIR=gnn_graph_partition_gtb GT_ROOT=srp_hull_gtbboxgrow_bgonly_am1。
--- 原 docstring ---
build_graph_mvssurf_occ.py — 複製自 build_graph_mvssurf.py(原檔不改),唯一差別:Voronoi 擴張範圍改成 hull 實心 occupancy(不只修正殼),
  因為修正殼會斷開、斷處擴張不過去 → 碎塊圖上到不了主體(RESULT_fragment_cause_new_s0.md)。2026-11-29 使用者:先小範圍確認。
以下為 build_graph_mvssurf.py 說明:
build_graph_mvssurf.py — 複製自 build_graph_v3.py(原檔不改),上游換成 MVS 修正殼 + 做法 A(SPEC_mvssurf_pipeline_20261128.md §4)。
★ 新檔(2026-11-28,使用者確認規格)。與 v3 的差別只有:
  1. 群 = srp_hull_semclusterMVSSe2_r640f16_am1_<g>;Voronoi 擴張範圍 = 修正殼 srp_hull_mvssurf_r640f16_am1(labels==1),不是 hull 原殼。
  2. 群 CLIP:每視角,甜甜圈遮罩(kept_object_masks − 手臂遮罩 → donut 0.8;第一張包含;手臂像素除外;往內縮 2 像素,同分群)
     內每個深度像素的 MVS 點(r640_dr float16)落入的群,加上該遮罩的 clip_donut_feats 列(L2 正規化),點數加權平均後 L2 正規化。
  3. 另存 GT 網格純度(不進模型、不改標籤):n_pur = 群內真實 voxel 中主物體佔比、n_main = 主物體編號、n_real = 真實 voxel 數
     (srp_hull_meshowner_am1);e_pur_min = 兩端 n_pur 較小者。
以下為 v3 原說明:
build_graph_v3.py — 合併 GNN v3 的圖(DESIGN_merge_gnn_v3_20261127.md §9 步驟 1)。每場一個 npz。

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
import cv2
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "srp" / "io"), str(Path(__file__).resolve().parents[2] / "srp" / "stage2_instances")]
import camera as cam, masks as MK, viewpoints as VP   # noqa: E402
REPO = Path(__file__).resolve().parents[2]; EVAL = REPO / "data" / "eval"
OUT = EVAL / os.environ.get("OUT_DIR", "gnn_graph_partition")   # 2026-12-18 opt-in:重訓用 gnn_graph_partition_gtb;不設 = 原行為
HULL = "srp_hull_mv2bgonly_v12_am1"; BASE = "srp_hull_semclsPart_bgonly_am1_{g}"; SHELL = "srp_hull_mvssurf_bgonlyB_am1"; MVS = "r640_wsbox"; PART = "mv2bg_partition"; OWNER = "srp_hull_meshowner_bgonly_am1"
GT = os.environ.get("GT_ROOT", "srp_hull_gtbboxgrow_am1")   # 2026-12-18 opt-in:重訓用 srp_hull_gtbboxgrow_bgonly_am1;不設 = 原行為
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
    hz = np.load(EVAL / HULL / sc / "hull.npz"); gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"])
    sz = np.load(EVAL / SHELL / sc / "instances.npz")
    if not np.array_equal(sz["occupancy"], hz["occupancy"]): raise ValueError(f"{sc}: 修正殼與 hull 不符")
    surf = sz["labels"] == 1
    if ((lab > 0) & ~surf).any():
        raise ValueError(f"{sc}: 群 voxel 不在修正殼")
    # 群 CLIP:MVS 點 × 新遮罩(不重疊區域)特徵
    gsum = {}; gcnt = {}
    mdir = EVAL / "mvsanywhere" / sc / MVS; mmeta = json.loads((mdir / "meta.json").read_text()); H0, W0 = mmeta["input_hw"]
    want = set(VP.selected_view_names(12)); sdir = REPO / "data" / "captures_fast" / f"multi_{sc.split('_')[0]}" / sc
    for vw in mmeta["views"]:
        if vw not in want: continue
        vd = EVAL / PART / sc / vw
        f = np.load(vd / "clip_feats.npy").astype(np.float64)
        rl = cv2.imread(str(vd / "regions.png"), cv2.IMREAD_UNCHANGED)
        if rl is None or int(rl.max()) != len(f): raise ValueError(f"{sc} {vw}: 特徵列數 {len(f)} != 區域數 {None if rl is None else int(rl.max())}")
        if len(f) == 0: continue
        nr = np.linalg.norm(f, axis=1, keepdims=True); f = np.where(nr > 0, f / np.maximum(nr, 1e-12), 0.0)
        mid = rl.astype(np.int32) - 1                                         # -1 = 無區域;k-1 = 區域 k = 特徵列 k-1
        d = np.load(mdir / f"depth_{vw}.npz")["depth"].astype(np.float32); Hd, Wd = d.shape
        if (Hd, Wd) != mid.shape: mid = cv2.resize(mid, (Wd, Hd), interpolation=cv2.INTER_NEAREST)
        ok = (mid >= 0) & np.isfinite(d) & (d > 0)
        C, Rb = cam.load_pose(sdir / f"{vw}_pose.json"); Rw, t = cam.pose_to_w2c(C, Rb); K = cam.intrinsics(W0, H0); K[0] *= Wd / W0; K[1] *= Hd / H0
        yy, xx = np.nonzero(ok); z = d[yy, xx]
        Pw = (np.stack([(xx + 0.5 - K[0, 2]) / K[0, 0] * z, (yy + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1) - t) @ Rw
        ix = np.floor((Pw - gm) / vs).astype(int); inb = np.all((ix >= 0) & (ix < np.array(lab.shape)), 1)
        gpt = np.zeros(len(ix), np.int32); gpt[inb] = lab[tuple(ix[inb].T)]; sel = gpt > 0
        rows = mid[yy[sel], xx[sel]].astype(np.int64)
        for k_, r_ in zip(gpt[sel].tolist(), rows.tolist()):
            gsum[k_] = gsum.get(k_, 0) + f[r_]; gcnt[k_] = gcnt.get(k_, 0) + 1
    gids = [int(k) for k in np.unique(lab[lab > 0])]
    oz = np.load(EVAL / OWNER / sc / "owner.npz"); owner = oz["owner"]
    gz = np.load(EVAL / GT / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gl = gz["labels"]
    n_xyz, n_ptr, n_size, n_diam, n_clip, n_cok, n_cen, lam, obj = [], [0], [], [], [], [], [], [], []
    n_real, n_main, n_pur = [], [], []
    vox_of = {}
    for k in gids:
        idx = np.argwhere(lab == k).astype(np.float64); vox_of[k] = idx
        cen = idx.mean(0); n_cen.append(cen); n_xyz.append((idx - cen).astype(np.float16)); n_ptr.append(n_ptr[-1] + len(idx))
        n_size.append(np.log(len(idx)))
        n_diam.append(diameter(idx))
        c = np.cov(idx.T) if len(idx) > 1 else np.zeros((3, 3))
        lam.append(np.sort(np.linalg.eigvalsh(c))[::-1] + EPS_VAR)
        if k in gsum:
            v = gsum[k]; nv = np.linalg.norm(v); n_clip.append(v / nv if nv > 0 else v); n_cok.append(int(nv > 0))
        else:
            n_clip.append(np.zeros(512)); n_cok.append(0)
        oo = owner[lab == k]; rr = oo[(oo >= 1) & (oo <= N)]
        n_real.append(int(rr.size)); mo = int(np.bincount(rr).argmax()) if rr.size else 0; n_main.append(mo); n_pur.append(float((rr == mo).mean()) if rr.size else 0.0)
        t = gl[lab == k]; t = t[(t >= 1) & (t <= N)]
        obj.append(i2n[int(np.bincount(t).argmax())] if t.size else None)
    g2i = {k: i for i, k in enumerate(gids)}
    E = voronoi_edges(lab, sz["occupancy"].astype(bool))      # ★ 沿 hull 實心 occupancy 擴張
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
             e_y=np.array(e_y, np.int8), n_real=np.array(n_real, np.int32), n_main=np.array(n_main, np.int16), n_pur=np.array(n_pur, np.float32),
             e_pur_min=np.array([min(n_pur[i], n_pur[j]) for i, j in zip(e_src, e_dst)], np.float32))
    for k_, v_ in d.items():
        if v_.dtype.kind == "f" and not np.isfinite(v_.astype(np.float64)).all():
            raise ValueError(f"{sc}: {k_} 有 NaN/inf")
    meta = dict(script="build_graph_partition.py", shell=SHELL, mask_erode_px=0, owner=OWNER, mvs=MVS, regions=PART, when=datetime.now().isoformat(timespec="seconds"), hull=HULL, base=BASE.format(g=g), clipidx="不用(改由 MVS 點×新遮罩特徵)",
                gt=GT, edges="Voronoi 沿 hull 實心 occupancy(grey_dilation max 平手)", n_nodes=len(gids), n_edges=len(E),
                e_feat="|dcx|,|dcy|,|dcz|,dmin,|log λ1比|,|log λ1λ2比|,|log λ1λ2λ3比|,|log 數比|,clip_cos", eps_var=EPS_VAR,
                clip="遮罩特徵 L2 正規化 → MVS 點數加權平均 → L2 正規化", y="1 同物體/0 不同/-1 無物體/-2 GEX")
    np.savez_compressed(OUT / f"{sc}.npz", **d, build_meta=json.dumps(meta, ensure_ascii=False))
    return len(gids), len(E)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for sc in sys.argv[1:]:
        if (OUT / f"{sc}.npz").exists(): raise FileExistsError(OUT / f"{sc}.npz")
        n, e = process(sc); print(sc, n, e, flush=True)


if __name__ == "__main__":
    main()
