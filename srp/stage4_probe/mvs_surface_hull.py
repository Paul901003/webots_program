#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""mvs_surface_hull.py — 用 MVS 修正殼:hull occupancy 內任何 voxel 有 ≥2 視角 MVS 點落入即為新殼(真實表面);不刪任何 voxel。

★ 新檔(2026-11-28,使用者同意規格:「我就是要修正殼」)。mvs_confirm_hull.py 不改。
與 mvs_confirm_hull.py(現行標記,conf = hull 原殼 surface & support≥2)唯一差別:**不要求原本在 hull 最外層殼上**。
  其餘逐字同:MVSAnywhere r640_dr float16 深度;前景 = kept_object_masks 聯集 − srp_arm_masks 手臂剪影,最近鄰縮到深度解析度;
  像素中心 +0.5 反投影(內參依深度解析度分別縮放 x/y);點只算落點 voxel(floor);同視角同 voxel 只記 1 次;MIN_VIEWS = 2。
  點落在 hull occupancy 外 → 不算。hull 一個 voxel 都不動;原殼不在新殼者保留但不分群(labels 0)。
輸出(已存在 raise):data/eval/srp_hull_mvssurf_r640f16_am1/<場>/instances.npz:labels(1 = 新殼)、occupancy(原 hull)、grid_min、
  voxel_size、support_views(uint8)、build_meta。
用法:mvs_surface_hull.py <場...>
"""
import json, os, sys
from datetime import datetime
from pathlib import Path
import cv2, numpy as np
R = Path(__file__).resolve().parents[2]; EV = R / "data" / "eval"
sys.path.insert(0, str(R / "srp" / "io"))
import camera as cam, masks as MK   # noqa: E402
HULL = "srp_hull_mv2_v12_am1"; MVSA = "r640_dr"; OUT = EV / "srp_hull_mvssurf_r640f16_am1"; MIN_VIEWS = 2


def run(sc):
    out = OUT / sc
    if out.exists(): raise FileExistsError(out)
    hz = np.load(EV / HULL / sc / "hull.npz"); occ = hz["occupancy"].astype(bool); gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"]); shape = np.array(occ.shape)
    mdir = EV / "mvsanywhere" / sc / MVSA; meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    if meta["depth_range"] != "hullbbox" or meta["target_image_size"] != [480, 640]: raise ValueError(f"{sc}: MVSAnywhere 設定不符")
    H0, W0 = meta["input_hw"]; sdir = R / "data" / "captures_fast" / f"multi_{sc.split('_')[0]}" / sc
    support = np.zeros(occ.shape, np.uint8)
    for v in meta["views"]:
        d = np.load(mdir / f"depth_{v}.npz")["depth"].astype(np.float32); H, W = d.shape
        fg = np.zeros((H0, W0), bool)
        for b, _ in MK.kept_object_masks(EV / "mobilesamv2_fast" / sc / v): fg |= b
        ap = EV / "srp_arm_masks" / sc / f"{v}_arm.png"
        if ap.is_file(): fg &= ~(cv2.imread(str(ap), 0) > 127)
        if (H, W) != (H0, W0): fg = cv2.resize(fg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        ok = fg & np.isfinite(d) & (d > 0)
        C, Rb = cam.load_pose(sdir / f"{v}_pose.json"); Rw, t = cam.pose_to_w2c(C, Rb)
        K = cam.intrinsics(W0, H0); K[0] *= W / W0; K[1] *= H / H0
        vv, uu = np.nonzero(ok); z = d[vv, uu]
        Xc = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0] * z, (vv + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1); Pw = (Xc - t) @ Rw
        ix = np.floor((Pw - gm) / vs).astype(int); inb = np.all((ix >= 0) & (ix < shape), 1); ix = ix[inb]
        hit = np.zeros(occ.shape, bool); hit[tuple(ix.T)] = True; support += hit.astype(np.uint8)
    new = occ & (support >= MIN_VIEWS)
    labels = np.zeros(occ.shape, np.int32); labels[new] = 1
    surf = hz["surface"].astype(bool) & occ
    bm = dict(script="srp/stage4_probe/mvs_surface_hull.py", when=datetime.now().isoformat(timespec="seconds"), hull_root=HULL, mvsanywhere=f"mvsanywhere/<場>/{MVSA}",
              depth="float16 npz", min_views=MIN_VIEWS, neighborhood="只落點 voxel", fg_rule="kept_object_masks 聯集 − 手臂剪影",
              rule="新殼 = occupancy 內任何 voxel 且 support ≥ 2(不要求原殼);不刪 voxel", label="1 = 新殼;0 = 其餘佔據",
              stats=dict(n_new=int(new.sum()), n_new_on_orig_shell=int((new & surf).sum()), n_new_inside=int((new & ~surf).sum()), n_orig_shell=int(surf.sum())))
    out.mkdir(parents=True)
    np.savez_compressed(out / "instances.npz", labels=labels, occupancy=hz["occupancy"], grid_min=hz["grid_min"], voxel_size=hz["voxel_size"],
                        support_views=support, build_meta=json.dumps(bm, ensure_ascii=False))
    return bm["stats"]


if __name__ == "__main__":
    for sc in sys.argv[1:]:
        print(json.dumps({"scene": sc, **run(sc)}), flush=True)
