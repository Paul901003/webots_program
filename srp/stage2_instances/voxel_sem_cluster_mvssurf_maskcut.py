#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""voxel_sem_cluster_mvssurf_maskcut.py — (複製自 voxel_sem_cluster_mvssurf.py,原檔不改)A 加上遮罩身分:
  同語意類別、26 相鄰的兩 voxel,只要某個兩端都有遮罩號的視角(甜甜圈遮罩、往內縮 MASK_ERODE、MVS 點多數)遮罩號不同就切開;
  預設不做小塊併回(MERGE_SMALL=0,使用者 11-28:切碎交給網路);MERGE_SMALL=1 為對照版(只能經沒被切開的相鄰對併回)。
以下為 voxel_sem_cluster_mvssurf.py 的說明:複製自 voxel_sem_cluster_reassign_soliddrop_mvsmark_keepsmall.py(原檔不改),改在【MVS 修正殼】上分群。

★ 新檔(2026-11-28,使用者:「用修正殼」;規格「做法 A」)。兩處改動,其餘逐字相同(CLIP 分類、甜甜圈、手臂丟棄、keepsmall 小塊規則):
  1. 候選 voxel = srp_hull_mvssurf_r640f16_am1 的 labels==1(MVS 修正殼,可含 hull 內部 voxel),不再是 hull 原殼 surface。
  2. 投票改用 MVS 點(與修正殼同一份 r640_dr float16 深度、同落點規則):每視角,甜甜圈遮罩內(第一張包含的遮罩、手臂像素除外)
     每個深度像素反投影 1 點 → 落進的修正殼 voxel 替該遮罩的語意類別投一票(權重 1/距離,同原檔)。不再用 z-buffer、不再用 MVS 標記過濾。
原說明:
voxel_sem_cluster_reassign_soliddrop_mvsmark_keepsmall.py — 複製自 voxel_sem_cluster_reassign_soliddrop_mvsmark.py(原檔不改),
★ 唯一差別(2026-11-26 使用者同意):小塊(<MIN_VOX)規則
  原:26 鄰接到【任何語意群】的大實例 → 併進相鄰最多者;不相鄰 → 丟(label 0)。
  新:只併進 26 鄰接且【同一語意群 gid】的大實例(多個取相鄰最多);找不到 → 自成一個新實例,不丟。
  另存 small_mask(原本屬於小塊的 voxel)供一致性檢查:小塊以外的 voxel 群號必須與 mvsmark 版完全相同。
--- mvsmark 版 docstring ---
voxel_sem_cluster_reassign_soliddrop_mvsmark.py — 複製自 voxel_sem_cluster_reassign_soliddrop.py(原檔不改),唯一差別:
  footprint 投票只讓「MVS 標記」的表面 voxel 拿票(MVS_MARK_ROOT/<場>/instances.npz 的 labels==1,
  由 srp/stage4_probe/mvs_confirm_hull.py 產;預設 srp_hull_mvsconfirm0_am1 = 只算落點、≥2 視角)。
  未標記的表面 voxel 不拿票 → 投票後無群號(其餘 reassign / 小塊合併 / 輸出完全同原檔)。2026-11-25 使用者選「先做 1」。
  ⚠ 只支援 VOTE=footprint、OBS_CAND=0(標記陣列依 np.nonzero(surface) 順序索引,與原檔 P 相同)。

--- 原檔 docstring ---
voxel_sem_cluster_reassign_fpvote.py — reassign 版的「整顆 voxel 投票」變體(複製自 voxel_sem_cluster_reassign.py)。

★ 與 reassign 唯一差別:投票不再用 voxel 中心那 1 像素查遮罩,改用 footprint zbuffer(vox_at)——
  每個被某 voxel 認領(最前)的像素,都讓那顆 voxel 依該像素的遮罩投票。目的:救回「中心取整落遮罩外、
  但 footprint 有碰到遮罩」的邊界 voxel,減少無標籤/散點。其餘(表面 voxel、可見性、分群、reNN、div 下游)全同。
  不改原檔。用法/env 與 reassign 相同。

--- 原 docstring ---
= voxel_sem_cluster_surf.py(表面 voxel + z-buffer 投票) × donut(去大遮罩) 組合版。

= voxel_sem_cluster_surf.py(表面 voxel + z-buffer 投票) + 去除大遮罩(挖洞/甜甜圈)+ 重算 CLIP。
挖洞邏輯與特徵快取(clip_donut_feats.npy)沿用 voxel_sem_cluster_donut(donut 全跑已存 367 場,直接讀不重算)。
其餘(表面 voxel、z-buffer、分群、投票 argmax、3D 連通、來源遮罩)全同 surf。
可視化: SRP_VIZ_ARGS="<scene> 1 srp_hull_semcluster_surf_donut cubes" webots worlds/hull_viz.wbt
用法: ./voxel_sem_cluster_surf_donut.py [scene|group|(空=全部)] [--n-views 12] [--sem-thr 0.4]
env: SAM_ROOT HULL_ROOT CAPTURES_ROOT ARM_MASK_ROOT OUT_ROOT NEST_THR(0.8)
"""
import argparse, os, sys, json, glob, datetime as _dt
_here = __import__("pathlib").Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_here / "srp" / "io"))
sys.path.insert(0, str(_here / "srp" / "stage2_instances"))
import numpy as np, cv2
from pathlib import Path
from collections import defaultdict
from scipy import ndimage
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
import camera as cam, masks as MK, mask_clip_cluster as MC, viewpoints as VP
import cg_associate as CG   # 免深度 z-buffer
from voxel_sem_cluster_donut import donut_masks, donut_feats   # 去大遮罩挖洞 + 甜甜圈特徵快取

REPO = Path(__file__).resolve().parents[2]
CAPTURES = Path(os.environ.get("CAPTURES_ROOT", str(REPO / "data" / "captures_fast")))
SAM_ROOT = Path(os.environ.get("SAM_ROOT", str(REPO / "data" / "eval" / "sam_only_fast")))
HULL_ROOT = Path(os.environ.get("HULL_ROOT", str(REPO / "data" / "eval" / "srp_hull_v12")))
ARM = Path(os.environ.get("ARM_MASK_ROOT", str(REPO / "data" / "eval" / "srp_arm_masks")))
OUT_ROOT = REPO / "data" / "eval" / os.environ.get("OUT_ROOT", "srp_hull_semcluster_surf_donut")
MVS_MARK_ROOT = os.environ.get("MVS_MARK_ROOT", "srp_hull_mvsconfirm0_am1")   # 本版不用
MVSSURF_ROOT = os.environ.get("MVSSURF_ROOT", "srp_hull_mvssurf_r640f16_am1")
MASK_ERODE = float(os.environ.get("MASK_ERODE", "2"))   # 本檔預設 2(11-28 定)
MERGE_SMALL = os.environ.get("MERGE_SMALL", "0") == "1"
CUTSTAT = {}
SMALL_MASK = {}
MIN_VOX = int(os.environ.get("MIN_VOX", "50"))
NEST_THR = float(os.environ.get("NEST_THR", "0.8"))
DROP_ARM = os.environ.get("DROP_ARM", "1") == "1"          # ★分群前去掉手臂+夾爪遮罩(用 srp_arm_masks,含夾爪)
ARM_DROP_THR = float(os.environ.get("ARM_DROP_THR", "0.5"))  # 遮罩 ≥此比例落在手臂剪影內 → 視為手臂/夾爪遮罩,丟
DEBIAS = os.environ.get("DEBIAS", "1") == "1"
VOTE = os.environ.get("VOTE", "footprint")             # footprint|center(兩者都用實心遮擋)
_BG = MC.F_BG.astype(np.float64) if DEBIAS else None


def debias_feats(F):
    F = F.astype(np.float64)
    if DEBIAS and _BG is not None:
        F = F - (F @ _BG)[:, None] * _BG[None, :]
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)


def semantic_cluster(sc, n_views, sem_thr):
    group = sc.split("_")[0]; sdir = CAPTURES / f"multi_{group}" / sc
    z = np.load(HULL_ROOT / sc / "hull.npz")
    gm = z["grid_min"]; vs = float(z["voxel_size"])
    _ms = np.load(REPO / "data" / "eval" / MVSSURF_ROOT / sc / "instances.npz")
    if _ms["labels"].shape != z["occupancy"].shape or not np.array_equal(_ms["occupancy"], z["occupancy"]): raise ValueError(f"{sc}: 修正殼與 hull 網格不符")
    occ = _ms["labels"] == 1; shape = occ.shape                                          # ★ MVS 修正殼 voxel
    vox = np.array(np.nonzero(occ)).T; P = gm + (vox + 0.5) * vs; M = len(vox)
    # ★★ 修 zbuffer 只用薄殼遮擋的 bug:改用完整實心 occupancy 當遮擋物,被實心擋的底/背面才會正確排除
    SOLID = z["occupancy"]; ovox = np.array(np.nonzero(SOLID)).T; oP = gm + (ovox + 0.5) * vs
    surf_grid = np.full(shape, -1, np.int64); surf_grid[tuple(vox.T)] = np.arange(M)
    surf_of_occ = surf_grid[tuple(ovox.T)]                 # 每 occ voxel → surf index(-1=內部)
    def zbuf_surf(C_, Rb_, W_, H_):                        # z-buffer 用實心遮擋,回每像素最前的 surf voxel index(-1=內部/無)
        va = CG.zbuffer_visible(oP, C_, Rb_, W_, H_, vs)
        out = np.full(len(va), -1, np.int64); m = va >= 0; out[m] = surf_of_occ[va[m]]
        return out
    want = set(VP.selected_view_names(n_views)) if n_views else None
    vdata = []; allf = []; ref = []
    for vd in sorted((SAM_ROOT / sc).glob("view_*")):
        if want is not None and vd.name not in want: continue
        pf = sdir / f"{vd.name}_pose.json"
        if not pf.is_file(): continue
        km = MK.kept_object_masks(vd); ms0 = [m for m, _ in km]; names = [nm for _, nm in km]
        if not ms0: continue
        ap = ARM / sc / f"{vd.name}_arm.png"
        arm = (cv2.imread(str(ap), 0) > 127) if ap.is_file() else None
        if DROP_ARM and arm is not None:         # ★分群前:落在手臂+夾爪剪影 ≥ARM_DROP_THR 的遮罩,丟(不進特徵/分群/投票)
            keep = [k for k, m in enumerate(ms0)
                    if (m & arm).sum() / max(int(m.sum()), 1) < ARM_DROP_THR]
            ms0 = [ms0[k] for k in keep]; names = [names[k] for k in keep]
            if not ms0: continue
        ms = donut_masks(ms0, thr=NEST_THR)      # ★去大遮罩:含子遮罩的父遮罩挖成甜甜圈
        C, Rb = cam.load_pose(pf); Rwc, t = cam.pose_to_w2c(C, Rb)
        K = cam.intrinsics(ms[0].shape[1], ms[0].shape[0])
        rgb = cv2.cvtColor(cv2.imread(str(sdir / f"{vd.name}.png")), cv2.COLOR_BGR2RGB)
        vi = len(vdata)
        fmap = donut_feats(vd, rgb, ms, names)   # ★甜甜圈 CLIP(讀 clip_donut_feats.npy 快取,donut 已存)
        for mi, nm in enumerate(names):
            f = fmap.get(nm)
            if f is not None: allf.append(f); ref.append((vi, mi))
        vdata.append((ms, C, Rwc, t, K, arm, names, vd.name, Rb))
    labels = np.zeros(shape, np.int32)
    if len(allf) < 2:
        return labels, gm, vs, {}, {}
    F = debias_feats(np.array(allf))
    cl = fcluster(linkage(pdist(F, "cosine"), "average"), t=sem_thr, criterion="distance")
    mlabel = {r: int(c) for r, c in zip(ref, cl)}
    mask_cluster = defaultdict(dict)
    for (vi, mi), c in mlabel.items():
        mask_cluster[vdata[vi][7]][vdata[vi][6][mi]] = int(c)
    if os.environ.get("OBS_CAND", "0") == "1":     # ★候選只留「≥1視角 zbuffer 最前(可觀測)」,排除從來不可見(遮擋)A
        zf = np.zeros(M, int)
        for (ms_, C_, Rwc_, t_, K_, arm_, names_, vname_, Rb_) in vdata:
            H_, W_ = ms_[0].shape
            va = zbuf_surf(C_, Rb_, W_, H_).reshape(H_, W_)
            X_ = P @ Rwc_.T + t_; zc_ = X_[:, 2]; ok_ = zc_ > 1e-9; zz_ = np.where(ok_, zc_, 1.0)
            u_ = np.round(K_[0, 0] * X_[:, 0] / zz_ + K_[0, 2]).astype(int)
            v_ = np.round(K_[1, 1] * X_[:, 1] / zz_ + K_[1, 2]).astype(int)
            inb_ = ok_ & (u_ >= 0) & (u_ < W_) & (v_ >= 0) & (v_ < H_); ii_ = np.where(inb_)[0]
            zf[ii_[va[v_[ii_], u_[ii_]] == ii_]] += 1
        obs = zf > 0
        vox = vox[obs]; P = P[obs]; M = len(vox)
    if os.environ.get("OBS_CAND", "0") == "1": raise ValueError("mvssurf 版不支援 OBS_CAND")
    vgrid = np.full(shape, -1, np.int64); vgrid[tuple(vox.T)] = np.arange(M)
    mdir = REPO / "data" / "eval" / "mvsanywhere" / sc / "r640_dr"; mmeta = json.loads((mdir / "meta.json").read_text()); H0, W0 = mmeta["input_hw"]
    votes = defaultdict(lambda: np.zeros(M))
    vmask = defaultdict(lambda: defaultdict(set))
    VMV = np.full((M, len(vdata)), -1, np.int64)
    for vi, (ms, C, Rwc, t, K, arm, names, vname, Rb) in enumerate(vdata):
        H, W = ms[0].shape
        mid = np.full((H, W), -1, np.int32)
        for mi_, m_ in enumerate(ms): mid[(mid < 0) & m_] = mi_
        if arm is not None: mid[arm] = -1
        d = np.load(mdir / f"depth_{vname}.npz")["depth"].astype(np.float32); Hd, Wd = d.shape
        if (Hd, Wd) != (H, W): mid = cv2.resize(mid, (Wd, Hd), interpolation=cv2.INTER_NEAREST)
        if MASK_ERODE > 0:                                  # opt-in(2026-11-28):遮罩邊界 ≤ MASK_ERODE 像素(深度解析度)不用;邊界 = 與 4 鄰遮罩號不同
            _e = np.zeros(mid.shape, bool); _d = mid[:, 1:] != mid[:, :-1]; _e[:, 1:] |= _d; _e[:, :-1] |= _d; _d = mid[1:] != mid[:-1]; _e[1:] |= _d; _e[:-1] |= _d
            mid = np.where(cv2.distanceTransform((~_e).astype(np.uint8), cv2.DIST_L2, 3) <= MASK_ERODE, -1, mid)
        ok = (mid >= 0) & np.isfinite(d) & (d > 0)
        Kd = cam.intrinsics(W0, H0); Kd[0] *= Wd / W0; Kd[1] *= Hd / H0
        yy, xx = np.nonzero(ok); zz_ = d[yy, xx]
        Pw = (np.stack([(xx + 0.5 - Kd[0, 2]) / Kd[0, 0] * zz_, (yy + 0.5 - Kd[1, 2]) / Kd[1, 1] * zz_, zz_], 1) - t) @ Rwc
        ix = np.floor((Pw - gm) / vs).astype(int); inb = np.all((ix >= 0) & (ix < np.array(shape)), 1)
        pv = np.full(len(ix), -1, np.int64); pv[inb] = vgrid[tuple(ix[inb].T)]; mf = mid[yy, xx]
        wt = 1.0 / np.maximum(np.linalg.norm(P - C, axis=1), 1e-3)
        _s = pv >= 0                                                   # ★ maskcut:每 voxel 在此視角的遮罩號 = 落入點的遮罩號多數(平手取小號,佔 <1%)
        if _s.any():
            _k = pv[_s] * 4096 + mf[_s]; _u, _c = np.unique(_k, return_counts=True); _vv = _u // 4096; _mm = _u % 4096
            _o = np.lexsort((-_c, _vv)); _vv, _mm = _vv[_o], _mm[_o]; _f = np.r_[True, _vv[1:] != _vv[:-1]]; VMV[_vv[_f], vi] = _mm[_f]
        for p, mi in zip(pv[pv >= 0].tolist(), mf[pv >= 0].tolist()):
            if (vi, mi) in mlabel:
                votes[mlabel[(vi, mi)]][p] += wt[p]
                vmask[int(p)][vname].add(names[mi])
    gl = list(votes.keys()); inst_masks = {}
    CUTSTAT.clear()
    if gl:
        Vt = np.stack([votes[g] for g in gl], 1); assign = Vt.argmax(1); has = Vt.max(1) > 0

        def imask(comp_p, gid):                                    # 該群來源遮罩(同原檔)
            md = defaultdict(set)
            for p in comp_p:
                for vw, fs in vmask.get(int(p), {}).items():
                    for fn in fs:
                        if mask_cluster.get(vw, {}).get(fn) == gid:
                            md[vw].add(fn)
            return {vw: sorted(fs) for vw, fs in sorted(md.items())}
        # ★ maskcut:同類別 26 相鄰 → 相連,除非某個兩端都有遮罩號的視角遮罩號不同(有證據才切)
        from scipy import sparse
        from scipy.sparse.csgraph import connected_components
        OFFS = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]
        hidx = np.nonzero(has)[0]; vg = np.full(shape, -1, np.int64); vg[tuple(vox[hidx].T)] = hidx
        Aa, Bb = [], []
        for dlt in OFFS:
            nb = vox[hidx] + np.array(dlt); ok_ = np.all((nb >= 0) & (nb < np.array(shape)), 1)
            j = np.full(len(hidx), -1, np.int64); j[ok_] = vg[tuple(nb[ok_].T)]; s_ = j >= 0
            Aa.append(hidx[s_]); Bb.append(j[s_])
        Aa = np.concatenate(Aa); Bb = np.concatenate(Bb)
        same = assign[Aa] == assign[Bb]
        va_, vb_ = VMV[Aa], VMV[Bb]; diff = ((va_ >= 0) & (vb_ >= 0) & (va_ != vb_)).any(1)
        keep = same & ~diff
        CUTSTAT.update(same_pairs=int(same.sum()), cut_by_mask=int((same & diff).sum()))
        gph = sparse.coo_matrix((np.ones(keep.sum()), (Aa[keep], Bb[keep])), shape=(M, M))
        _, comp = connected_components(gph, directed=False)
        comps = defaultdict(list)
        for p in hidx.tolist(): comps[int(comp[p])].append(p)
        cl = sorted(comps.values(), key=lambda x: -len(x))
        cid = {}; nid = 0
        if MERGE_SMALL:                                            # 對照版:小塊只能經「沒被切開」的同類別相鄰對併回大塊
            big = [c for c in cl if len(c) >= MIN_VOX]; small = [c for c in cl if len(c) < MIN_VOX]
            for c in big:
                nid += 1
                for p in c: cid[p] = nid
            pair_k = defaultdict(lambda: defaultdict(int))
            for a_, b_ in zip(Aa[keep].tolist(), Bb[keep].tolist()):
                pair_k[a_][b_] += 1; pair_k[b_][a_] += 1
            for c in small:
                cnt = defaultdict(int)
                for p in c:
                    for q, w in pair_k[p].items():
                        if q in cid: cnt[cid[q]] += w
                if cnt: t_ = max(cnt, key=cnt.get)
                else: nid += 1; t_ = nid
                for p in c: cid[p] = t_
        else:
            for c in cl:
                nid += 1
                for p in c: cid[p] = nid
        for p, k in cid.items(): labels[tuple(vox[p])] = k
        for k in range(1, nid + 1):
            cp = [p for p, kk in cid.items() if kk == k]
            if cp: inst_masks[k] = imask(cp, gl[assign[cp[0]]])
        SMALL_MASK[sc] = np.zeros(shape, bool)
    return labels, gm, vs, inst_masks, {v: dict(d) for v, d in mask_cluster.items()}


def process(sc, n_views, sem_thr):
    if not (HULL_ROOT / sc / "hull.npz").is_file():
        print(f"[skip] {sc}"); return
    if os.environ.get("FORCE", "") != "1" and (OUT_ROOT / sc / "instances.npz").is_file():
        return
    labels, gm, vs, inst_masks, mask_cluster = semantic_cluster(sc, n_views, sem_thr)
    out = OUT_ROOT / sc; out.mkdir(parents=True, exist_ok=True)
    meta = {"script": "voxel_sem_cluster_mvssurf_maskcut.py", "maskcut": "同類別相鄰、任一可比較視角遮罩號不同即切", "merge_small": MERGE_SMALL, "cutstat": dict(CUTSTAT), "mvssurf_root": MVSSURF_ROOT, "vote": "mvs_points(r640_dr f16,落點)", "occluder": "none(MVS 點即可見)", "reassign": ("經沒切開相鄰對併回" if MERGE_SMALL else "不併回"), "surface": "mvs修正殼", "zbuffer": False, "mask_erode_px": MASK_ERODE, "donut": True,
            "nest_thr": NEST_THR, "feat": "recomputed_clip_donut",
            "built": _dt.datetime.now().isoformat(timespec="seconds"),
            "hull_root": HULL_ROOT.name, "sam_root": SAM_ROOT.name, "captures_root": CAPTURES.name,
            "arm_root": ARM.name, "debias": DEBIAS, "sem_thr": sem_thr, "n_views": n_views, "min_vox": MIN_VOX,
            "drop_arm": DROP_ARM, "arm_drop_thr": ARM_DROP_THR}
    np.savez_compressed(out / "instances.npz", labels=labels, grid_min=gm, voxel_size=vs, small_mask=SMALL_MASK.pop(sc, np.zeros(labels.shape, bool)),
                        build_meta=json.dumps(meta, ensure_ascii=False))
    insts = [{"instance": i, "n_vox": int((labels == i).sum()), "masks": inst_masks.get(i, {})}
             for i in range(1, int(labels.max()) + 1) if (labels == i).any()]
    (out / "instances.json").write_text(json.dumps(
        {"scene": sc, "voxel": vs, "n_instances": len(insts), "meta": meta,
         "mask_clusters": mask_cluster, "instances": insts},
        indent=2, ensure_ascii=False))
    print(f"[{sc}] surf+去大遮罩 → {len(insts)} instance", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--n-views", type=int, default=12, dest="n_views")
    ap.add_argument("--sem-thr", type=float, default=0.4, dest="sem_thr")
    args = ap.parse_args()
    if not args.targets:
        scenes = sorted(Path(p).parent.name for p in glob.glob(str(HULL_ROOT / "*_scene*/hull.npz")))
    else:
        scenes = []
        for a in args.targets:
            if "scene" in a: scenes.append(a)
            else: scenes += [Path(p).parent.name for p in glob.glob(str(HULL_ROOT / f"{a}_scene*/hull.npz"))]
        scenes = sorted(set(scenes))
    for sc in scenes:
        try: process(sc, args.n_views, args.sem_thr)
        except Exception as e:
            import traceback; traceback.print_exc(); print(f"[err] {sc}: {e}")


if __name__ == "__main__":
    main()
