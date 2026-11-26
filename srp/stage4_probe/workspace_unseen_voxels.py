#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""workspace_unseen_voxels.py — 標出擺放工作空間內「有機會不出現在影像中」的 voxel,供 Webots 檢視與排除場景。

★ 新檔(2026-11-26,使用者要求)。不讀遮罩、不讀 GT;只用相機位姿 + 內參(所有場景 12 視角位姿相同,已驗)。
工作空間 = scene_gen/gen_nb_balanced.py 的擺放半球:中心 (center_x, 0, 0)、R = cam_r − WS_OFFSET(= 0.65 − 0.30 = 0.35 m),z ≥ 0。
網格 = 雕 hull 的格子(run_scene.py BOX_MIN/BOX_MAX、5 mm,voxel 中心投影、四捨五入,同 carve.py)。
每個 voxel 數「在幾個視角落在畫面外」out(z ≤ 0 或投影出 [0,W)×[0,H))。
labels(只標半球內):
  1 = out ≥ 2 → 現行雕刻規則(12 視角至少 11 次在前景內)下必定被刪
  2 = out = 1 → 只剩 1 次容許度,再有任一視角漏切就會被刪
  0 = 其餘(半球外,或 12 視角都在畫面內)
輸出:data/eval/srp_workspace_unseen_v12/<場>/instances.npz(每個指定場景放同一份,只為了讓 hull_viz 擺該場 GT 對照)
  + build_meta(視角、半球參數、各類 voxel 數)
用法:./workspace_unseen_voxels.py <場> [...]
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(REPO / "srp" / "scene_gen")); sys.path.insert(0, str(REPO / "srp" / "stage1_hull"))
import camera as cam              # noqa: E402
import viewpoints as VP           # noqa: E402
import gen_nb_balanced as GN      # noqa: E402
import run_scene as RS            # noqa: E402

OUT_ROOT = "srp_workspace_unseen_v12"
VS = 0.005
W, H = 1280, 720


def compute():
    views = sorted(VP.selected_view_names(12))
    d0 = REPO / "data" / "captures_fast" / "multi_stkb3" / "stkb3_scene0001"
    poses = [cam.load_pose(d0 / f"{v}_pose.json") for v in views]
    lo, hi = np.asarray(RS.BOX_MIN, float), np.asarray(RS.BOX_MAX, float)
    sh = tuple(np.round((hi - lo) / VS).astype(int))
    idx = np.indices(sh).reshape(3, -1).T; P = lo + (idx + 0.5) * VS
    K = cam.intrinsics(W, H); out = np.zeros(len(P), np.int16)
    for C, Rb in poses:
        Rw, t = cam.pose_to_w2c(C, Rb); X = P @ Rw.T + t; z = X[:, 2]; f = z > 0; zz = np.where(f, z, 1.0)
        u = np.round(K[0, 0] * X[:, 0] / zz + K[0, 2]); v = np.round(K[1, 1] * X[:, 1] / zz + K[1, 2])
        out += ~(f & (u >= 0) & (u < W) & (v >= 0) & (v < H))
    _, cx, cam_r = GN.load_viewpoints(); R = cam_r - GN.WS_OFFSET
    ins = np.linalg.norm(P - np.array([cx, GN.CENTER_Y, 0.0]), axis=1) <= R
    lab = np.zeros(len(P), np.int32); lab[ins & (out >= 2)] = 1; lab[ins & (out == 1)] = 2
    meta = dict(script="workspace_unseen_voxels.py", when=datetime.now().isoformat(timespec="seconds"), views=views,
                pose_source="captures_fast/multi_stkb3/stkb3_scene0001(全場景位姿相同)", image_wh=[W, H], voxel_size=VS,
                grid_min=lo.tolist(), grid_shape=[int(x) for x in sh], hemisphere=dict(center=[float(cx), float(GN.CENTER_Y), 0.0], radius=float(R)),
                label="1 = 半球內 ≥2 視角畫面外(必被刪);2 = 半球內恰 1 視角畫面外;0 = 其餘",
                n_hemisphere=int(ins.sum()), n_out_ge2=int((lab == 1).sum()), n_out_eq1=int((lab == 2).sum()),
                out_hist_hemisphere={int(k): int(((out == k) & ins).sum()) for k in range(13)})
    return lab.reshape(sh), lo, meta


def main():
    lab, lo, meta = compute()
    for sc in sys.argv[1:]:
        o = REPO / "data" / "eval" / OUT_ROOT / sc; o.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(o / "instances.npz", labels=lab, grid_min=lo, voxel_size=np.float64(VS),
                            build_meta=json.dumps(meta, ensure_ascii=False))
    print(json.dumps({k: meta[k] for k in ("hemisphere", "n_hemisphere", "n_out_ge2", "n_out_eq1")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
