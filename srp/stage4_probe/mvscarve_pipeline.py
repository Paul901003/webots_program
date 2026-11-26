#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""mvscarve_pipeline.py — 用 MVSAnywhere 估計深度挖掉 hull 鬼影,再跑長框真值與語意分群;逐場記錄各階段秒數。

★ 新檔(2026-11-25,使用者確認規格:容許誤差 10 mm、≥2 視角;另要求「記錄每場各階段時間」)。
  唯讀上游;只寫新 root:srp_hull_mvscarve_am1、srp_hull_gtbboxgrow_mvscarve_am1、srp_hull_semcluster_mvscarve_am1_stkb,
  以及 srp/stage4_probe/mvscarve_timing.csv。

前置:srp/stage4_probe/run_mvsanywhere.py <場> --res r1280 --depth-range hullbbox [--no-ply]
  → data/eval/mvsanywhere/<場>/r1280_dr/depth_<視角>.npy + meta.json(per_view 秒數)。
  「深度不行」= 深度相機;本檔只用 MVSAnywhere 估計深度,不讀 captures 的 depth.npy。

挖法(每個佔據 voxel 中心,逐視角):
  投影(srp/io/camera.py,同 hull)→ 像素在影像內、且落在「物體遮罩」內
  (mobilesamv2_fast 的 kept_object_masks 聯集,扣掉 srp_arm_masks 手臂剪影)→ 讀估計深度 d;
  voxel 相機深度 z < d − TOL ⇒ 此視角投「空」一票。「空」票 ≥ MIN_VOTES ⇒ 挖掉。
  TOL = 10 mm(物體像素深度誤差 p90 5.8 mm,stkb3_scene0001 r1280_dr 實測 + voxel 半對角 4.3 mm)。
  MIN_VOTES = 2(單一視角的離譜深度不能單獨挖掉真物體)。
  只挖表面前方;表面後方(內部)保留。
各階段(逐場計時,秒,不含直譯器啟動):
  mvsa_infer  = run_mvsanywhere 的 12 視角推論合計(讀 meta.json;模型載入另列一次)
  carve       = 讀 hull + 投影投票 + 寫新 hull.npz(含 surface,surface 定義同 add_surface_mask.surface_of)
  gtbbox      = gt_bbox_grow_labels.run(新 hull)
  semcluster  = voxel_sem_cluster_reassign_soliddrop.process(新 hull;參數同原 semcluster,已驗證舊 hull 重跑 labels 完全相同)
評估另由 eval_mvscarve.py 產生。
用法:./mvscarve_pipeline.py <場> [...]
"""
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EVAL = REPO / "data" / "eval"
SRC_HULL = "srp_hull_mv2_v12_am1"
NEW_HULL = "srp_hull_mvscarve_am1"
NEW_GT = "srp_hull_gtbboxgrow_mvscarve_am1"
NEW_SEM = "srp_hull_semcluster_mvscarve_am1_stkb"
MVSA_DIR = "r1280_dr"
TOL = 0.010
MIN_VOTES = 2
ARM_DROP = None   # 物體遮罩扣手臂剪影(像素層級);不丟整張遮罩

os.environ.update(SAM_ROOT=str(EVAL / "mobilesamv2_fast"), CAPTURES_ROOT=str(REPO / "data" / "captures_fast"),
                  ARM_MASK_ROOT=str(EVAL / "srp_arm_masks"), HULL_ROOT=str(EVAL / NEW_HULL), OUT_ROOT=NEW_SEM)
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); sys.path.insert(0, str(HERE))
import camera as cam                                     # noqa: E402
import masks as MK                                       # noqa: E402
from add_surface_mask import surface_of                  # noqa: E402
import gt_bbox_grow_labels as GB                         # noqa: E402
import voxel_sem_cluster_reassign_soliddrop as SC        # noqa: E402
GB.HULL_ROOT = NEW_HULL; GB.OUT_ROOT = NEW_GT
if SC.HULL_ROOT.name != NEW_HULL or SC.OUT_ROOT.name != NEW_SEM:
    raise RuntimeError(f"語意分群 root 未套用:{SC.HULL_ROOT} {SC.OUT_ROOT}")


def carve(sc):
    hz = np.load(EVAL / SRC_HULL / sc / "hull.npz")
    occ = hz["occupancy"].astype(bool); gm = hz["grid_min"].astype(float); vs = float(hz["voxel_size"])
    idx = np.array(np.nonzero(occ)).T; P = gm + (idx + 0.5) * vs
    mdir = EVAL / "mvsanywhere" / sc / MVSA_DIR
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    if meta["depth_range"] != "hullbbox" or meta["target_image_size"] != [720, 1280]:
        raise ValueError(f"{sc}: MVSAnywhere 設定不符 {meta['depth_range']} {meta['target_image_size']}")
    sdir = REPO / "data" / "captures_fast" / f"multi_{sc.split('_')[0]}" / sc
    votes = np.zeros(len(P), np.int16); per = {}
    for v in meta["views"]:
        d = np.load(mdir / f"depth_{v}.npy"); H, W = d.shape
        fg = np.zeros((H, W), bool)
        for b, _ in MK.kept_object_masks(EVAL / "mobilesamv2_fast" / sc / v):
            fg |= b
        ap = EVAL / "srp_arm_masks" / sc / f"{v}_arm.png"
        if ap.is_file():
            fg &= ~(cv2.imread(str(ap), 0) > 127)
        C, Rb = cam.load_pose(sdir / f"{v}_pose.json"); Rw, t = cam.pose_to_w2c(C, Rb); K = cam.intrinsics(W, H)
        X = P @ Rw.T + t; z = X[:, 2]; ok = z > 1e-6
        u = np.round(K[0, 0] * X[:, 0] / np.where(ok, z, 1) + K[0, 2] - 0.5).astype(int)
        w = np.round(K[1, 1] * X[:, 1] / np.where(ok, z, 1) + K[1, 2] - 0.5).astype(int)
        inb = ok & (u >= 0) & (u < W) & (w >= 0) & (w < H)
        ii = np.where(inb)[0]
        m = fg[w[ii], u[ii]]; ii = ii[m]
        free = z[ii] < d[w[ii], u[ii]] - TOL
        votes[ii[free]] += 1
        per[v] = dict(in_mask=int(len(ii)), free_votes=int(free.sum()))
    rm = votes >= MIN_VOTES
    new = occ.copy(); new[tuple(idx[rm].T)] = False
    bm = json.loads(str(hz["build_meta"]))
    bm2 = dict(script="mvscarve_pipeline.py", when=datetime.now().isoformat(timespec="seconds"), src_hull=SRC_HULL,
               src_build_meta=bm, mvsanywhere=f"mvsanywhere/<場>/{MVSA_DIR}", tol_m=TOL, min_votes=MIN_VOTES,
               fg_rule="kept_object_masks 聯集 − 手臂剪影", n_occ_src=int(occ.sum()), n_carved=int(rm.sum()),
               n_occ_new=int(new.sum()), per_view=per, voxel_size=vs, n_views=bm.get("n_views"), allow_miss=bm.get("allow_miss"))
    out = EVAL / NEW_HULL / sc; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "hull.npz", occupancy=new, observed=hz["observed"], grid_min=hz["grid_min"], voxel_size=hz["voxel_size"],
                        surface=surface_of(new).astype(np.uint8), build_meta=json.dumps(bm2, ensure_ascii=False))
    return bm2, float(sum(p["sec"] for p in meta["per_view"]))


def main():
    rows = []
    csvp = HERE / "mvscarve_timing.csv"
    for sc in sys.argv[1:]:
        t0 = time.time(); bm, t_mvsa = carve(sc); t_carve = time.time() - t0
        t0 = time.time(); GB.run(sc); t_gt = time.time() - t0
        t0 = time.time(); SC.process(sc, 12, 0.4); t_sem = time.time() - t0
        sm = json.loads(str(np.load(EVAL / NEW_SEM / sc / "instances.npz")["build_meta"]))
        if sm["hull_root"] != NEW_HULL:
            raise RuntimeError(f"{sc}: 語意分群讀到 {sm['hull_root']}")
        r = dict(scene=sc, mvsa_infer_sec=round(t_mvsa, 2), carve_sec=round(t_carve, 2), gtbbox_sec=round(t_gt, 2),
                 semcluster_sec=round(t_sem, 2), n_occ_src=bm["n_occ_src"], n_carved=bm["n_carved"], n_occ_new=bm["n_occ_new"])
        rows.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
    new = not csvp.is_file()
    with open(csvp, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
