#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""mvsanywhere_fg_ply.py — 把 run_mvsanywhere.py 的逐視角深度,只留前景像素,轉成點雲(對照 COLMAP 的前景遮罩做法)。

★ 新檔(2026-11-25)。唯讀 data/eval/mvsanywhere/<場>/<res>/depth_*.npy 與 meta.json;
  寫 data/eval/mvsanywhere/<場>/<res>_fg/fused.ply(+ meta.json)。
前景 = 該視角 kept_object_masks 的聯集(data/eval/mobilesamv2_fast/<場>/<視角>/masks),
  與 srp/stage2_instances/colmap_mvs.py L55–60 同規則(去地板/背景、不去手臂);縮到深度解析度用最近鄰。
反投影與 run_mvsanywhere.py 相同:camera.intrinsics 依輸出尺寸分別縮放 x/y,位姿 world_T_cam。
用法:./mvsanywhere_fg_ply.py <場> <res> [<res> ...]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "srp" / "io"))
import camera as cam       # noqa: E402
import masks as MK         # noqa: E402

SAM = REPO / "data" / "eval" / "mobilesamv2_fast"


def main():
    sc, ress = sys.argv[1], sys.argv[2:]
    sdir = REPO / "data" / "captures_fast" / f"multi_{sc.split('_')[0]}" / sc
    for rk in ress:
        src = REPO / "data" / "eval" / "mvsanywhere" / sc / rk
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        H0, W0 = meta["input_hw"]
        allP, allC, nfg = [], [], {}
        for v in meta["views"]:
            d = np.load(src / f"depth_{v}.npy"); h, w = d.shape
            km = MK.kept_object_masks(SAM / sc / v)
            fg = np.zeros((H0, W0), bool)
            for b, _ in km:
                fg |= b
            fg = cv2.resize(fg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            ok = fg & np.isfinite(d) & (d > 0); nfg[v] = int(ok.sum())
            C, Rb = cam.load_pose(sdir / f"{v}_pose.json"); Rw, t = cam.pose_to_w2c(C, Rb)
            T = np.eye(4); T[:3, :3] = Rw; T[:3, 3] = t; W = np.linalg.inv(T)
            K = cam.intrinsics(W0, H0); K[0] *= w / W0; K[1] *= h / H0
            uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
            Xc = np.stack([(uu[ok] - K[0, 2]) / K[0, 0] * d[ok], (vv[ok] - K[1, 2]) / K[1, 1] * d[ok], d[ok]], 1)
            allP.append(Xc @ W[:3, :3].T + W[:3, 3])
            im = cv2.cvtColor(cv2.imread(str(sdir / f"{v}.png")), cv2.COLOR_BGR2RGB)
            allC.append(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)[ok])
        P = np.concatenate(allP); Cc = np.concatenate(allC)
        out = src.parent / f"{rk}_fg"; out.mkdir(exist_ok=True)
        with open(out / "fused.ply", "w") as f:
            f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n"
                    "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            for p, c in zip(P, Cc):
                f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
        (out / "meta.json").write_text(json.dumps(dict(script="mvsanywhere_fg_ply.py", src=str(src.relative_to(REPO)),
                                                       fg_rule="kept_object_masks 聯集(同 colmap_mvs.py)", sam_root=SAM.name,
                                                       n_points=int(len(P)), n_fg_pixels=nfg), ensure_ascii=False, indent=1), encoding="utf-8")
        print(rk, "前景點數", len(P))


if __name__ == "__main__":
    main()
