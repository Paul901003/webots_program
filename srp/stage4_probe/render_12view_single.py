#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""render_12view_single.py — 每個視角一張單圖,三種各自 12 張。不進 Webots,純投影。

★ 新檔(2026-10-12)。唯讀來源,只寫輸出目錄。

三種:
  objects    原始拍攝影像(帶貼圖的真實物體)—— 直接複製 data/captures_fast 的 view_*.png
  semcluster 語意群(未合併)的實例體素投影
  gnnp<PP>   GNN 合併後的實例體素投影

投影是精確幾何:讀 view_*_pose.json 還原 K 與 world→camera(srp/io/camera.py),
把 instances.npz 的標籤體素中心投到影像;遠的先畫、近的覆蓋(painter's algorithm)。
背景用深灰(不疊原圖),與 objects 那組同解析度同視角,可直接並排或疊合。

用法: ./srp/stage4_probe/render_12view_single.py <scene> [...] [--pp 90]
                                                 [--out-root data/eval/viz_12view] [--overlay]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "srp" / "io"))
import camera as CAM            # noqa: E402
import viewpoints as VP         # noqa: E402

E = REPO / "data" / "eval"
CAP = REPO / "data" / "captures_fast"
VIEWS = sorted(VP.selected_view_names(12))
PAL = [(60, 60, 255), (60, 220, 60), (255, 140, 40), (40, 230, 230), (230, 60, 230),
       (255, 255, 60), (0, 140, 255), (160, 100, 255), (120, 220, 160), (200, 200, 200),
       (80, 180, 255), (255, 80, 140), (140, 255, 100), (0, 200, 120), (180, 120, 60),
       (255, 200, 120), (120, 160, 255), (90, 255, 220)]


def roots(scene, pp):
    g = "stkb" if scene.startswith("stkb") else ("occb" if scene.startswith("occb") else "nb")
    pre = "" if g == "stkb" else g
    out = [("semcluster", f"srp_hull_semcluster_reNNfpSd_am1_{g}"),
           (f"gnnp{pp}", f"srp_hull_divB_t101_{pre}GNL3{pp}")]
    res = []
    for tag, r in out:
        p = E / r / scene / "instances.npz"
        if not p.is_file() and g == "stkb":
            p2 = E / (r + "X") / scene / "instances.npz"
            if p2.is_file():
                p, r = p2, r + "X"
        if not p.is_file():
            raise SystemExit(f"[FAIL] 缺 {p}")
        res.append((tag, r, p))
    return g, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--pp", type=int, default=90)
    ap.add_argument("--out-root", default=str(REPO / "data" / "eval" / "viz_12view"))
    ap.add_argument("--overlay", action="store_true", help="畫在原圖上(預設畫在深灰底)")
    a = ap.parse_args()
    for sc in a.scenes:
        g, rs = roots(sc, a.pp)
        grp = sc.split("_")[0]
        od = Path(a.out_root) / sc
        od.mkdir(parents=True, exist_ok=True)
        # ① objects:直接複製原始拍攝圖
        for v in VIEWS:
            src = CAP / f"multi_{grp}" / sc / f"{v}.png"
            if not src.is_file():
                raise SystemExit(f"[FAIL] 缺 {src}")
            shutil.copyfile(src, od / f"objects_{sc}_{v}.png")
        # ② / ③ 體素投影
        for tag, root, npz in rs:
            z = np.load(npz)
            lab = z["labels"]; gm = z["grid_min"]; vs = float(z["voxel_size"])
            idx = np.argwhere(lab > 0); ids = lab[lab > 0]
            P = gm + (idx + 0.5) * vs
            nins = len(np.unique(ids))
            for v in VIEWS:
                img = cv2.imread(str(CAP / f"multi_{grp}" / sc / f"{v}.png"))
                H, W = img.shape[:2]
                C, Rb = CAM.load_pose(CAP / f"multi_{grp}" / sc / f"{v}_pose.json")
                Rw, t = CAM.pose_to_w2c(C, Rb)
                K = CAM.intrinsics(W, H)
                X = P @ Rw.T + t
                ok = X[:, 2] > 1e-6
                Xo, io = X[ok], ids[ok]
                uv = Xo @ K.T
                u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
                w_ = np.round(uv[:, 1] / uv[:, 2]).astype(int)
                inb = (u >= 0) & (u < W) & (w_ >= 0) & (w_ < H)
                u, w_, io, d = u[inb], w_[inb], io[inb], Xo[inb, 2]
                canvas = img.copy() if a.overlay else np.full((H, W, 3), 38, np.uint8)
                if a.overlay:
                    canvas = (0.35 * canvas).astype(np.uint8)
                for i in np.argsort(-d):            # 遠先畫,近覆蓋
                    cv2.circle(canvas, (int(u[i]), int(w_[i])), 3,
                               PAL[(int(io[i]) - 1) % len(PAL)], -1)
                cv2.imwrite(str(od / f"{tag}_{sc}_{v}.png"), canvas)
            print(f"  {sc} / {tag}: 12 張  instances={nins}  root={root}")
        print(f"[存檔] {od}  共 {len(list(od.glob('*.png')))} 張")


if __name__ == "__main__":
    main()
