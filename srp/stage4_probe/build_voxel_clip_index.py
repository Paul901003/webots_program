#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_voxel_clip_index.py — 逐表面 voxel 的 CLIP 特徵【索引】(哪個視角、哪張遮罩、幾個像素)。

★ 新檔(2026-11-25,使用者確認規格;「一像素多遮罩」使用者定:全部記 + 標第一張)。
  唯讀上游,只寫新 root data/eval/srp_voxel_clipidx_am1/。不改任何既有檔(只 import)。

為什麼:要訓練逐 voxel 輸出、零樣本(不綁類別)的網路,CLIP 要當 voxel 的輸入特徵。
  直接存 512 維特徵 4898 場約 40 GB(估計);改存索引,訓練時再查 clip_donut_feats.npy,
  多視角怎麼合成可在訓練端換。

拿什麼(與語意分群 voxel_sem_cluster_reassign_soliddrop.py 同一份資料、同一套處理):
  hull     data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz           occupancy / surface / grid_min / voxel_size
  遮罩     data/eval/mobilesamv2_fast/<場>/<視角>/masks/mask_*.png
  特徵     同目錄 clip_donut_feats.npy(列 = sorted(masks/*.png),只讀)
  手臂     data/eval/srp_arm_masks/<場>/<視角>_arm.png
  位姿     data/captures_fast/multi_<場名前綴,如 stkb3>/<場>/<視角>_pose.json
  視角     viewpoints.selected_view_names(12)(A-3)
做什麼(每個視角):
  1. 遮罩處理照語意分群順序:kept_object_masks(去地板/背景)→ 去手臂(遮罩 ≥0.5 落在手臂剪影)
     → donut_masks(NEST_THR=0.8 挖甜甜圈)。
  2. z-buffer:CG.zbuffer_visible(實心 occupancy 遮擋,footprint)→ 每像素最前的 occupancy voxel
     → 轉成表面 voxel index(內部 = -1)。
  3. 每個「最前為表面 voxel、且非手臂」的像素:記下【所有】覆蓋它的(挖洞後)遮罩;
     另標「第一張」= 依遮罩檔名順序(實測 = 面積由大到小)第一張【有有效特徵】的遮罩
     (與語意分群 footprint 投票的 `(vi,mi) in mlabel and m[y,x]` + break 同規則)。
輸出:data/eval/srp_voxel_clipidx_am1/<場>/clipidx.npz
  views (V,)                         視角名(順序 = 本檔索引的視角 index)
  e_v/e_p/e_m (E,) int               稀疏:視角 index / 表面 voxel index / 遮罩檔 index(= clip_donut_feats 列)
  e_all (E,)                         該遮罩覆蓋該 voxel 的像素數
  e_first (E,)                       其中該遮罩是「第一張」的像素數
  e_feat_ok (E,) bool                該遮罩的 donut 特徵是否有效(非 NaN)
  f_v/f_p/f_front/f_arm/f_nomask     每(視角, voxel):最前像素數 / 其中手臂像素 / 其中無任何遮罩的像素
  n_surf、build_meta
  表面 voxel index 順序 = np.nonzero(hull['surface'])(與 vis_index_12v_v2 相同)。
一致性檢查(raise):
  - 語意分群 instances.json meta 的 hull/sam/arm root、nest_thr、arm_drop_thr、n_views 與本檔相同
  - clip_donut_feats 列數 == 該視角遮罩檔數
  - 每(視角, voxel)的最前像素數 == vis_index_12v_v2 的 tot(逐筆完全相同,含筆數)
  - f_front == f_arm + f_nomask + 有遮罩像素;有遮罩像素 == 該(視角,voxel)的 e_first 總和 + 只被無效特徵遮罩覆蓋的像素
  - 語意分群每個實例的來源遮罩(instances.json masks[視角])⊆ 該實例 voxel 上的「第一張」遮罩集合
用法:./build_voxel_clip_index.py <scene> [<scene> ...]
"""
import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "io"))
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import camera as cam                                       # noqa: E402
import masks as MK                                         # noqa: E402
import viewpoints as VP                                    # noqa: E402
import cg_associate as CG                                  # noqa: E402
from voxel_sem_cluster_donut import donut_masks            # noqa: E402

EVAL = REPO / "data" / "eval"
HULL = "srp_hull_mv2_v12_am1"
SAM = "mobilesamv2_fast"
ARM = "srp_arm_masks"
CAPT = REPO / "data" / "captures_fast"
NEST_THR = 0.8
ARM_DROP_THR = 0.5
N_VIEWS = 12
OUT_ROOT = "srp_voxel_clipidx_am1"
SEM = {"stkb": "srp_hull_semcluster_reNNfpSd_am1_stkb", "occb": "srp_hull_semcluster_reNNfpSd_am1_occb",
       "nb": "srp_hull_semcluster_reNNfpSd_am1_nb"}


def grp(sc):
    for g in ("stkb", "occb", "nb"):
        if sc.startswith(g):
            return g
    raise ValueError(sc)


def run(sc):
    g = grp(sc)
    sj = json.loads((EVAL / SEM[g] / sc / "instances.json").read_text())
    sm = sj["meta"]
    for k, v in (("hull_root", HULL), ("sam_root", SAM), ("arm_root", ARM), ("nest_thr", NEST_THR),
                 ("arm_drop_thr", ARM_DROP_THR), ("n_views", N_VIEWS), ("vote", "footprint"), ("occluder", "solid")):
        if sm.get(k) != v:
            raise ValueError(f"{sc}: 語意分群 meta {k}={sm.get(k)} != {v}")
    hz = np.load(EVAL / HULL / sc / "hull.npz")
    surf = hz["surface"].astype(bool); occ = hz["occupancy"].astype(bool)
    gm = hz["grid_min"]; vs = float(hz["voxel_size"]); shape = surf.shape
    vox = np.array(np.nonzero(surf)).T; M = len(vox)
    ovox = np.array(np.nonzero(occ)).T; oP = gm + (ovox + 0.5) * vs
    sg = np.full(shape, -1, np.int64); sg[tuple(vox.T)] = np.arange(M)
    surf_of_occ = sg[tuple(ovox.T)]
    views = sorted(VP.selected_view_names(N_VIEWS))
    E = defaultdict(list); F = defaultdict(list)
    n_overlap_px = n_cov_px = n_badfeat_only = 0
    used_views = []
    for vn in views:
        vd = EVAL / SAM / sc / vn
        allnames = [q.name for q in sorted((vd / "masks").glob("mask_*.png"))]
        feats = np.load(vd / "clip_donut_feats.npy")
        if len(feats) != len(allnames):
            raise ValueError(f"{sc}/{vn}: clip_donut_feats 列數 {len(feats)} != 遮罩數 {len(allnames)}")
        km = MK.kept_object_masks(vd); ms0 = [m for m, _ in km]; names = [n for _, n in km]
        ap = EVAL / ARM / sc / f"{vn}_arm.png"
        arm = (cv2.imread(str(ap), 0) > 127) if ap.is_file() else None
        if arm is not None:
            keep = [k for k, m in enumerate(ms0) if (m & arm).sum() / max(int(m.sum()), 1) < ARM_DROP_THR]
            ms0 = [ms0[k] for k in keep]; names = [names[k] for k in keep]
        pf = CAPT / f"multi_{sc.split('_')[0]}" / sc / f"{vn}_pose.json"   # 同語意分群:multi_<stkb3> 這層
        if not pf.is_file():
            raise FileNotFoundError(pf)
        C, Rb = cam.load_pose(pf)
        H, W = (ms0[0].shape if ms0 else cv2.imread(str(vd / "masks" / allnames[0]), 0).shape)
        va = CG.zbuffer_visible(oP, C, Rb, W, H, vs)
        pa = np.full(len(va), -1, np.int64); okv = va >= 0; pa[okv] = surf_of_occ[va[okv]]
        pa = pa.reshape(H, W)
        front = pa >= 0
        vi = len(used_views); used_views.append(vn)
        armpx = front & arm if arm is not None else np.zeros_like(front)
        use = front & ~armpx
        ms = donut_masks(ms0, thr=NEST_THR) if ms0 else []
        midx = [allnames.index(n) for n in names]
        fok = [not np.isnan(feats[i]).any() for i in midx]
        claimed = np.zeros((H, W), bool); covered = np.zeros((H, W), np.int32)
        for k, m in enumerate(ms):
            mk = m & use
            covered += mk
            if not mk.any():
                continue
            pk = pa[mk]
            c_all = np.bincount(pk, minlength=M)
            if fok[k]:
                fst = mk & ~claimed; claimed |= fst
                c_first = np.bincount(pa[fst], minlength=M)
            else:
                c_first = np.zeros(M, np.int64)
            for p in np.nonzero(c_all)[0]:
                E["v"].append(vi); E["p"].append(int(p)); E["m"].append(midx[k])
                E["all"].append(int(c_all[p])); E["first"].append(int(c_first[p])); E["ok"].append(fok[k])
        n_cov_px += int((covered >= 1).sum()); n_overlap_px += int((covered >= 2).sum())
        n_badfeat_only += int(((covered >= 1) & ~claimed).sum())
        c_front = np.bincount(pa[front], minlength=M)
        c_arm = np.bincount(pa[armpx], minlength=M)
        c_nom = np.bincount(pa[use & (covered == 0)], minlength=M)
        c_cov = np.bincount(pa[use & (covered >= 1)], minlength=M)
        c_cl = np.bincount(pa[claimed], minlength=M)
        c_bad = np.bincount(pa[(covered >= 1) & ~claimed], minlength=M)
        if not np.array_equal(c_front, c_arm + c_nom + c_cov) or not np.array_equal(c_cov, c_cl + c_bad):
            raise AssertionError(f"{sc}/{vn}: 像素分帳不符")
        for p in np.nonzero(c_front)[0]:
            F["v"].append(vi); F["p"].append(int(p)); F["front"].append(int(c_front[p]))
            F["arm"].append(int(c_arm[p])); F["nomask"].append(int(c_nom[p]))
    # ── 與 vis_index 逐筆比對最前像素數 ──
    Z = np.load(EVAL / HULL / sc / "vis_index_12v_v2.npz")
    if int(Z["n_surf"]) != M:
        raise ValueError(f"{sc}: vis_index n_surf {int(Z['n_surf'])} != {M}")
    zv = [str(x) for x in Z["views"]]
    ref = {(zv[int(a)], int(b)): int(c) for a, b, c in zip(Z["tot_v"], Z["tot_p"], Z["tot_c"]) if int(c) > 0}
    mine = {(used_views[a], b): c for a, b, c in zip(F["v"], F["p"], F["front"])}
    if ref != mine:
        diff = len(set(ref.items()) ^ set(mine.items()))
        raise AssertionError(f"{sc}: 最前像素數與 vis_index 不同({diff} 筆差異;vis {len(ref)} 筆 / 本檔 {len(mine)} 筆)")
    # ── 語意分群實例的來源遮罩 ⊆ 該實例 voxel 上的第一張遮罩 ──
    labs = np.load(EVAL / SEM[g] / sc / "instances.npz")["labels"][tuple(vox.T)]
    first_set = defaultdict(set)
    for a, p, m, f in zip(E["v"], E["p"], E["m"], E["first"]):
        if f > 0 and labs[p] > 0:
            first_set[(int(labs[p]), used_views[a])].add(m)
    n_chk = 0
    for inst in sj["instances"]:
        i = inst["instance"]
        for vw, fns in inst["masks"].items():
            names_all = [q.name for q in sorted((EVAL / SAM / sc / vw / "masks").glob("mask_*.png"))]
            want = {names_all.index(fn) for fn in fns}
            if not want <= first_set[(i, vw)]:
                raise AssertionError(f"{sc}: 實例 {i} 視角 {vw} 來源遮罩 {sorted(want - first_set[(i, vw)])} 不在第一張集合")
            n_chk += len(want)
    meta = dict(script="build_voxel_clip_index.py", when=datetime.now().isoformat(timespec="seconds"),
                hull_root=HULL, sam_root=SAM, arm_root=ARM, captures_root=CAPT.name, feat_file="clip_donut_feats.npy",
                nest_thr=NEST_THR, arm_drop_thr=ARM_DROP_THR, n_views=N_VIEWS, zbuffer="CG.zbuffer_visible solid occupancy",
                first_rule="依遮罩檔名順序(實測面積遞減)第一張有效特徵遮罩,同語意分群 footprint 投票",
                n_surf=M, n_entries=len(E["v"]), n_cov_px=n_cov_px, n_overlap_px=n_overlap_px,
                n_badfeat_only_px=n_badfeat_only, n_vis_index_pairs=len(ref), n_semcluster_masks_checked=n_chk)
    out = EVAL / OUT_ROOT / sc; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "clipidx.npz", views=np.array(used_views),
                        e_v=np.array(E["v"], np.int8), e_p=np.array(E["p"], np.int32), e_m=np.array(E["m"], np.int16),
                        e_all=np.array(E["all"], np.int32), e_first=np.array(E["first"], np.int32),
                        e_feat_ok=np.array(E["ok"], bool),
                        f_v=np.array(F["v"], np.int8), f_p=np.array(F["p"], np.int32), f_front=np.array(F["front"], np.int32),
                        f_arm=np.array(F["arm"], np.int32), f_nomask=np.array(F["nomask"], np.int32),
                        n_surf=M, build_meta=json.dumps(meta, ensure_ascii=False))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    for sc in a.scenes:
        print(json.dumps(run(sc), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
