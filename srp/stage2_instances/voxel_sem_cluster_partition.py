#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""voxel_sem_cluster_partition.py — 用【不重疊新遮罩】(partition_masks_bg.py 產)做語意分群 → 建實例。

★ 新檔(2026-12-18,使用者同意規格)。複製自 voxel_sem_cluster_mvssurf.py(原檔不改),分類/投票/建實例邏輯逐字相同,只換輸入與下列決定:
  - 遮罩 = data/eval/mv2bg_partition/<場>/<視角>/regions.png 的區域(SAM 遮罩 ∩ 與空場景不同的像素,依覆蓋遮罩組合切成互不重疊,區域邊界 1px 已去)。
    特徵 = 同目錄 clip_feats.npy(第 k 列 = 區域 k+1)。不再做 kept_object_masks 過濾、手臂丟棄、挖洞、手臂像素遮擋(使用者 12-17 判定)。
  - hull = srp_hull_mv2bgonly_v12_am1;修正殼 = srp_hull_mvssurf_bgonlyB_am1(labels==1);MVS 深度 = mvsanywhere/<場>/r640_wsbox。
  - MASK_ERODE = 0(使用者 12-18:新遮罩已去邊界,不再內縮 2px)。
  - 照原樣(使用者 12-18):區域圖最近鄰縮到深度解析度;權重 1/距離;argmax;同類別 26 連通;MIN_VOX=50 小塊只併同類別鄰接大塊、否則自成實例。
  - 分類:去偏(F_BG)→ 1−cosine average linkage → 距離 sem_thr=0.4 切。
一致性:區域數 = 特徵列數 = regions.png 最大值;修正殼 occupancy = hull occupancy;每場回報縮圖後一個像素都不剩的區域數。
輸出 data/eval/srp_hull_semclsPart_bgonly_am1_<nb|occb|stkb>/<場>/instances.npz/.json(build_meta);已存在 → raise(不覆蓋)。
用法:voxel_sem_cluster_partition.py <場...>
"""
import argparse, os, sys, json, time, datetime as _dt
_here = __import__("pathlib").Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_here / "srp" / "io"))
sys.path.insert(0, str(_here / "srp" / "stage2_instances"))
import numpy as np, cv2
from pathlib import Path
from collections import defaultdict
from scipy import ndimage
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
import camera as cam, mask_clip_cluster as MC, viewpoints as VP

REPO = _here
EV = REPO / "data" / "eval"
CAPTURES = REPO / "data" / "captures_fast"
PART = EV / "mv2bg_partition"
HULL_ROOT = "srp_hull_mv2bgonly_v12_am1"
MVSSURF_ROOT = "srp_hull_mvssurf_bgonlyB_am1"
MVS_RES = "r640_wsbox"
OUT_PREFIX = "srp_hull_semclsPart_bgonly_am1"          # 輸出 = data/eval/<OUT_PREFIX>_<nb|occb|stkb>/<場>(同 stage_records 的 <root>_<g> 慣例)
MIN_VOX = 50
SEM_THR = 0.4
_BG = MC.F_BG.astype(np.float64)


def debias_feats(F):
    F = F.astype(np.float64)
    F = F - (F @ _BG)[:, None] * _BG[None, :]
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)


def semantic_cluster(sc, n_views):
    sdir = CAPTURES / f"multi_{sc.split('_')[0]}" / sc       # 同 partition_masks_bg.py
    if not sdir.is_dir(): raise FileNotFoundError(sdir)
    z = np.load(EV / HULL_ROOT / sc / "hull.npz")
    gm = z["grid_min"]; vs = float(z["voxel_size"])
    _ms = np.load(EV / MVSSURF_ROOT / sc / "instances.npz")
    if _ms["labels"].shape != z["occupancy"].shape or not np.array_equal(_ms["occupancy"], z["occupancy"]): raise ValueError(f"{sc}: 修正殼與 hull 網格不符")
    occ = _ms["labels"] == 1; shape = occ.shape
    vox = np.array(np.nonzero(occ)).T; P = gm + (vox + 0.5) * vs; M = len(vox)
    views = sorted(VP.selected_view_names(n_views))
    vdata = []; allf = []; ref = []; n_regions = 0
    for vn in views:
        vd = PART / sc / vn
        lab = cv2.imread(str(vd / "regions.png"), cv2.IMREAD_UNCHANGED)
        if lab is None: raise FileNotFoundError(vd / "regions.png")
        F = np.load(vd / "clip_feats.npy"); rj = json.load(open(vd / "regions.json"))
        K = len(rj["regions"])
        if F.shape[0] != K or int(lab.max()) != K or [r["id"] for r in rj["regions"]] != list(range(1, K + 1)):
            raise AssertionError(f"{sc}/{vn}: 區域數不一致 feats={F.shape[0]} json={K} png_max={int(lab.max())}")
        if not np.isfinite(F).all(): raise ValueError(f"{sc}/{vn}: 特徵有 NaN/inf")
        pf = sdir / f"{vn}_pose.json"
        C, Rb = cam.load_pose(pf); Rwc, t = cam.pose_to_w2c(C, Rb)
        vi = len(vdata)
        for k in range(K): allf.append(F[k]); ref.append((vi, k))
        n_regions += K
        vdata.append((lab.astype(np.int32) - 1, C, Rwc, t, vn))     # mid:-1 = 無區域,k-1 = 區域 k
    labels = np.zeros(shape, np.int32)
    if len(allf) < 2: raise ValueError(f"{sc}: 區域 < 2")
    Fd = debias_feats(np.array(allf))
    cl = fcluster(linkage(pdist(Fd, "cosine"), "average"), t=SEM_THR, criterion="distance")
    mlabel = {r: int(c) for r, c in zip(ref, cl)}
    region_class = defaultdict(dict)
    for (vi, k), c in mlabel.items(): region_class[vdata[vi][4]][k + 1] = int(c)
    vgrid = np.full(shape, -1, np.int64); vgrid[tuple(vox.T)] = np.arange(M)
    mdir = REPO / "data" / "eval" / "mvsanywhere" / sc / MVS_RES; mmeta = json.loads((mdir / "meta.json").read_text()); H0, W0 = mmeta["input_hw"]
    votes = defaultdict(lambda: np.zeros(M))
    vmask = defaultdict(lambda: defaultdict(set))
    vanished = 0
    for vi, (mid, C, Rwc, t, vname) in enumerate(vdata):
        H, W = mid.shape
        if (H, W) != (H0, W0): raise AssertionError(f"{sc}/{vname}: 影像 {H}x{W} != MVS input_hw {H0}x{W0}")
        d = np.load(mdir / f"depth_{vname}.npz")["depth"].astype(np.float32); Hd, Wd = d.shape
        Kall = int(mid.max()) + 1
        if (Hd, Wd) != (H, W): mid = cv2.resize(mid, (Wd, Hd), interpolation=cv2.INTER_NEAREST)
        vanished += Kall - len(np.setdiff1d(np.unique(mid), [-1]))
        ok = (mid >= 0) & np.isfinite(d) & (d > 0)
        Kd = cam.intrinsics(W0, H0); Kd[0] *= Wd / W0; Kd[1] *= Hd / H0
        yy, xx = np.nonzero(ok); zz_ = d[yy, xx]
        Pw = (np.stack([(xx + 0.5 - Kd[0, 2]) / Kd[0, 0] * zz_, (yy + 0.5 - Kd[1, 2]) / Kd[1, 1] * zz_, zz_], 1) - t) @ Rwc
        ix = np.floor((Pw - gm) / vs).astype(int); inb = np.all((ix >= 0) & (ix < np.array(shape)), 1)
        pv = np.full(len(ix), -1, np.int64); pv[inb] = vgrid[tuple(ix[inb].T)]; mf = mid[yy, xx]
        wt = 1.0 / np.maximum(np.linalg.norm(P - C, axis=1), 1e-3)
        for p, mi in zip(pv[pv >= 0].tolist(), mf[pv >= 0].tolist()):
            votes[mlabel[(vi, mi)]][p] += wt[p]
            vmask[int(p)][vname].add(mi + 1)
    gl = list(votes.keys()); inst_regions = {}
    small_mask = np.zeros(shape, bool)
    if gl:
        Vt = np.stack([votes[g] for g in gl], 1); assign = Vt.argmax(1); has = Vt.max(1) > 0
        st = ndimage.generate_binary_structure(3, 3)
        big = []; small = []
        for gi in range(len(gl)):
            sel = has & (assign == gi)
            if not sel.any(): continue
            sel_p = np.where(sel)[0]
            m3 = np.zeros(shape, bool); m3[tuple(vox[sel_p].T)] = True
            lab3, n = ndimage.label(m3, st)
            labs_at = lab3[tuple(vox[sel_p].T)]
            for c in range(1, n + 1):
                comp_p = sel_p[labs_at == c]
                (big if len(comp_p) >= MIN_VOX else small).append((comp_p, gl[gi]))

        def iregions(comp_p, gid):
            md = defaultdict(set)
            for p in comp_p:
                for vw, rs in vmask.get(int(p), {}).items():
                    for r in rs:
                        if region_class[vw].get(r) == gid: md[vw].add(r)
            return {vw: sorted(rs) for vw, rs in sorted(md.items())}

        nid = 0; big_gid = {}
        for comp_p, gid in big:
            nid += 1; labels[tuple(vox[comp_p].T)] = nid; inst_regions[nid] = iregions(comp_p, gid); big_gid[nid] = gid
        big_snapshot = labels.copy()
        for comp_p, gid in small:
            cm = np.zeros(shape, bool); cm[tuple(vox[comp_p].T)] = True; small_mask |= cm
            dil = ndimage.binary_dilation(cm, st)
            neigh = big_snapshot[dil & (big_snapshot > 0)]
            neigh = neigh[np.array([big_gid[int(x)] == gid for x in neigh], bool)] if neigh.size else neigh
            if neigh.size > 0:
                u, c = np.unique(neigh, return_counts=True)
                labels[tuple(vox[comp_p].T)] = int(u[c.argmax()])
            else:
                nid += 1; labels[tuple(vox[comp_p].T)] = nid; inst_regions[nid] = iregions(comp_p, gid)
    stats = dict(n_regions=n_regions, n_classes=int(cl.max()), regions_vanished_at_depth_res=int(vanished),
                 cand_vox=int(M), voted_vox=int((labels > 0).sum()))
    return labels, gm, vs, inst_regions, {v: {str(k): c for k, c in d.items()} for v, d in region_class.items()}, small_mask, stats, views


def out_dir(sc):
    import re
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    return EV / f"{OUT_PREFIX}_{g}" / sc


def process(sc, n_views):
    out = out_dir(sc)
    if out.exists(): raise FileExistsError(out)
    t0 = time.time()
    labels, gm, vs, inst_regions, region_class, small_mask, stats, views = semantic_cluster(sc, n_views)
    meta = {"script": "srp/stage2_instances/voxel_sem_cluster_partition.py", "built": _dt.datetime.now().isoformat(timespec="seconds"),
            "regions_root": PART.name, "hull_root": HULL_ROOT, "mvssurf_root": MVSSURF_ROOT, "mvs_depth": MVS_RES,
            "captures_root": CAPTURES.name, "views": views, "n_views": n_views,
            "debias": True, "fbg": "srp/stage2_instances/clip_fbg_vitb32.npy", "linkage": "average, 1-cosine", "sem_thr": SEM_THR,
            "vote": "mvs_points 落點, 權重 1/距離, 區域圖最近鄰縮到深度解析度", "mask_erode_px": 0, "arm": "不擋(空場景差已排除)",
            "min_vox": MIN_VOX, "reassign": "samegroup_or_keep", **stats}
    out.mkdir(parents=True)
    np.savez_compressed(out / "instances.npz", labels=labels, grid_min=gm, voxel_size=vs, small_mask=small_mask,
                        build_meta=json.dumps(meta, ensure_ascii=False))
    insts = [{"instance": i, "n_vox": int((labels == i).sum()), "regions": inst_regions.get(i, {})}
             for i in range(1, int(labels.max()) + 1) if (labels == i).any()]
    (out / "instances.json").write_text(json.dumps(
        {"scene": sc, "voxel": vs, "n_instances": len(insts), "meta": meta, "region_class": region_class, "instances": insts},
        indent=2, ensure_ascii=False))
    print(json.dumps({"scene": sc, "instances": len(insts), **stats, "sec": round(time.time() - t0, 2)}, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--n-views", type=int, default=12, dest="n_views")
    a = ap.parse_args()
    for sc in a.scenes: process(sc, a.n_views)


if __name__ == "__main__":
    main()
