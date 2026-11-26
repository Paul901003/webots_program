#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""viz_merge_compare.py — 同一場、同一組 12 視角,比較「語意群 / 手工規則 / GBM19 / GNN」
合併後的實例(把實例體素投影回影像,近者覆蓋遠者)。唯讀,只輸出圖。

四列唯一的變因是合併方法:同一個 hull(srp_hull_mv2_v12_am1)、同一份語意群
(srp_hull_semcluster_reNNfpSd_am1_<組>)、同一組 A-3 12 視角。
用法: ./srp/stage4_probe/viz_merge_compare.py <scene> [<scene> ...] [--pp 90] [--out-dir DIR]
"""
import argparse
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


def roots(scene, pp):
    g = "stkb" if scene.startswith("stkb") else ("occb" if scene.startswith("occb") else "nb")
    pre = "" if g == "stkb" else g
    hand = {"stkb": "srp_hull_divB_t60_FULL99", "occb": "srp_hull_divB_t60_occbSP99",
            "nb": "srp_hull_divB_t60_nbSP99"}[g]
    out = [("semcluster", f"srp_hull_semcluster_reNNfpSd_am1_{g}"),
           ("hand-rule SPAN0.99 th0.60", hand),
           (f"GBM19 p0.{pp}", f"srp_hull_divB_t101_{pre}SC19{pp}"),
           (f"GNN p0.{pp}", f"srp_hull_divB_t101_{pre}GNL3{pp}")]
    res = []
    for nm, r in out:
        p = E / r / scene / "instances.npz"
        if not p.is_file() and g == "stkb":          # stkb 的 294 場在 X 版 root
            p2 = E / (r + "X") / scene / "instances.npz"
            if p2.is_file():
                p = p2
        if not p.is_file():
            raise SystemExit(f"[FAIL] 缺 {p}")
        res.append((nm, p))
    return g, res


def draw(img, npz, K, Rw, t):
    z = np.load(npz)
    lab = z["labels"]; gm = z["grid_min"]; vs = float(z["voxel_size"])
    idx = np.argwhere(lab > 0)
    ids = lab[lab > 0]
    P = gm + (idx + 0.5) * vs
    X = P @ Rw.T + t
    ok = X[:, 2] > 1e-6
    X, ids = X[ok], ids[ok]
    uv = X @ K.T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
    v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
    H, W = img.shape[:2]
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, ids, d = u[inb], v[inb], ids[inb], X[inb, 2]
    o = (0.35 * img).astype(np.uint8)
    order = np.argsort(-d)                      # 遠的先畫,近的覆蓋
    rng = np.random.default_rng(11)
    pal = rng.integers(60, 255, (int(lab.max()) + 2, 3))
    for i in order:
        cv2.circle(o, (int(u[i]), int(v[i])), 2, pal[ids[i]].tolist(), -1)
    return o, int(len(np.unique(ids)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--pp", type=int, default=90)
    ap.add_argument("--out-dir", default="/home/cho/.claude/jobs/341444f0/tmp")
    a = ap.parse_args()
    for sc in a.scenes:
        g, rs = roots(sc, a.pp)
        grp = sc.split("_")[0]
        rows = []
        for nm, npz in rs:
            cells = []
            n_last = 0
            for v in VIEWS:
                img = cv2.imread(str(CAP / f"multi_{grp}" / sc / f"{v}.png"))
                C, Rb = CAM.load_pose(CAP / f"multi_{grp}" / sc / f"{v}_pose.json")
                Rw, t = CAM.pose_to_w2c(C, Rb)
                K = CAM.intrinsics(img.shape[1], img.shape[0])
                o, n = draw(img, npz, K, Rw, t)
                n_last = n
                o = cv2.resize(o, (520, 293))
                cv2.rectangle(o, (0, 0), (519, 24), (0, 0, 0), -1)
                cv2.putText(o, v, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.rectangle(o, (0, 0), (519, 292), (40, 40, 40), 1)
                cells.append(o)
            band = np.zeros((34, 520 * 12, 3), np.uint8)
            cv2.putText(band, f"{nm}   instances={n_last}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            rows += [band, np.hstack(cells)]
        img = np.vstack(rows)
        hdr = np.zeros((44, img.shape[1], 3), np.uint8)
        cv2.putText(hdr, f"{sc}   hull=srp_hull_mv2_v12_am1   12 views (A-3)",
                    (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        out = Path(a.out_dir) / f"merge4_{sc}.png"
        cv2.imwrite(str(out), np.vstack([hdr, img]))
        print(f"[存檔] {out}")


if __name__ == "__main__":
    main()
