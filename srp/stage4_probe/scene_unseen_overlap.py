#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""scene_unseen_overlap.py — 逐場逐物體:GT 網格是否超出擺放半球,以及 GT 實體碰到「看不到區」多少 voxel。

★ 新檔(2026-11-26,使用者要求:超出半球 + 碰紅區/藍區一起跑,供排除場景)。唯讀;寫 CSV。
看不到區(與 workspace_unseen_voxels.py 同一套投影;所有場景 12 視角位姿相同):
  紅 = ≥2 視角在畫面外(現行雕刻規則必刪);藍 = 恰 1 視角在畫面外。
  ★ 這裡用**整個雕刻格子**(不限半球),因為超出半球的物體部分也要算。
GT:eval_geom3d.mesh_world(annotations 位姿 + CAD)頂點 → 超出半球(中心 (0.35,0,0)、R 0.35)的頂點比例與最遠距離;
    eval_mesh.solid_mesh_occ(use_cache=False)實體 voxel → 落在紅/藍區的數量。
輸出:<out>.csv 每列一物體:scene, group, obj, n_vert, vert_out_frac, max_dist_m, n_solid, n_red, n_blue
用法:./scene_unseen_overlap.py <場景清單檔> <out.csv>
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import workspace_unseen_voxels as WU   # noqa: E402
import eval_geom3d as EG               # noqa: E402
import eval_mesh as EM                 # noqa: E402

C = np.array([0.35, 0.0, 0.0]); R = 0.35


def out_count():
    # 重算整格的 out(WU.compute 只回半球內標籤;這裡要全格)
    import camera as cam, viewpoints as VP
    views = sorted(VP.selected_view_names(12))
    d0 = REPO / "data" / "captures_fast" / "multi_stkb3" / "stkb3_scene0001"
    poses = [cam.load_pose(d0 / f"{v}_pose.json") for v in views]
    lo, hi = np.asarray(WU.RS.BOX_MIN, float), np.asarray(WU.RS.BOX_MAX, float)
    sh = tuple(np.round((hi - lo) / WU.VS).astype(int)); idx = np.indices(sh).reshape(3, -1).T; P = lo + (idx + 0.5) * WU.VS
    K = cam.intrinsics(WU.W, WU.H); out = np.zeros(len(P), np.int16)
    for Cc, Rb in poses:
        Rw, t = cam.pose_to_w2c(Cc, Rb); X = P @ Rw.T + t; z = X[:, 2]; f = z > 0; zz = np.where(f, z, 1.0)
        u = np.round(K[0, 0] * X[:, 0] / zz + K[0, 2]); v = np.round(K[1, 1] * X[:, 1] / zz + K[1, 2])
        out += ~(f & (u >= 0) & (u < WU.W) & (v >= 0) & (v < WU.H))
    return out.reshape(sh), lo, sh


def main():
    scenes = Path(sys.argv[1]).read_text().split(); outp = Path(sys.argv[2])
    out, lo, sh = out_count(); red = out >= 2; blue = out == 1
    rows = []
    for sc in scenes:
        g = re.match(r"([a-z]+)\d_", sc).group(1)
        mw = EG.mesh_world(sc)
        solid = EM.solid_mesh_occ(sc, lo, WU.VS, sh, use_cache=False)
        for n, m in mw.items():
            V = np.asarray(m.vertices); d = np.linalg.norm(V - C, axis=1)
            so = solid.get(n)
            ns = int(so.sum()) if so is not None else -1
            rows.append(dict(scene=sc, group=g, obj=n, n_vert=len(V), vert_out_frac=round(float((d > R).mean()), 5),
                             max_dist_m=round(float(d.max()), 4), n_solid=ns,
                             n_red=int((so & red).sum()) if so is not None else -1,
                             n_blue=int((so & blue).sum()) if so is not None else -1))
    with open(outp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(scenes)} 場 {len(rows)} 物體 → {outp}")


if __name__ == "__main__":
    main()
