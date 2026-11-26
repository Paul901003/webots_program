#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""viz_inst_masks.py — 一個方法 × 一個場景 = 一張圖(12 視角 4×3)。檔名 = 方法_場景。

★ 新檔(2026-10-12)。唯讀。不覆蓋 viz_merge_masks.py(那支是四列並排)。

畫的是 instances.json 的 `instances[i]["masks"]`:每個實例在各視角對應的 SAM 遮罩。
**同一個實例在同一視角的多張遮罩先聯集再畫** → 一個實例一塊、一條外輪廓、一個編號,
所以「這張圖有幾塊」= 這個方法在該視角分出幾個東西。同一實例在 12 視角同色(固定配色)。

用法: ./srp/stage4_probe/viz_inst_masks.py <scene> [...] [--pp 90] [--out-dir DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "srp" / "io"))
import viewpoints as VP         # noqa: E402

E = REPO / "data" / "eval"
CAP = REPO / "data" / "captures_fast"
SAM = E / "mobilesamv2_fast"
VIEWS = sorted(VP.selected_view_names(12))
# 固定配色(BGR),循環使用
PAL = [(60, 60, 255), (60, 220, 60), (255, 140, 40), (40, 230, 230), (230, 60, 230),
       (255, 255, 60), (0, 140, 255), (160, 100, 255), (120, 220, 160), (200, 200, 200),
       (80, 180, 255), (255, 80, 140), (140, 255, 100), (0, 200, 120), (180, 120, 60),
       (255, 200, 120), (120, 160, 255), (90, 255, 220)]


def methods(scene, pp):
    g = "stkb" if scene.startswith("stkb") else ("occb" if scene.startswith("occb") else "nb")
    pre = "" if g == "stkb" else g
    hand = {"stkb": "srp_hull_divB_t60_FULL99", "occb": "srp_hull_divB_t60_occbSP99",
            "nb": "srp_hull_divB_t60_nbSP99"}[g]
    want = [("semcluster", "semcluster (no merge)", f"srp_hull_semcluster_reNNfpSd_am1_{g}"),
            ("handrule", "hand-rule SPAN0.99 th0.60", hand),
            (f"gbm19p{pp}", f"GBM19 p0.{pp}", f"srp_hull_divB_t101_{pre}SC19{pp}"),
            (f"gnnp{pp}", f"GNN p0.{pp}", f"srp_hull_divB_t101_{pre}GNL3{pp}")]
    out = []
    for tag, nm, r in want:
        p = E / r / scene / "instances.json"
        if not p.is_file() and g == "stkb":
            p2 = E / (r + "X") / scene / "instances.json"
            if p2.is_file():
                p, r = p2, r + "X"
        if not p.is_file():
            raise SystemExit(f"[FAIL] 缺 {p}")
        out.append((tag, nm, r, p))
    return g, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--pp", type=int, default=90)
    ap.add_argument("--out-dir", default="/home/cho/.claude/jobs/341444f0/tmp")
    a = ap.parse_args()
    for sc in a.scenes:
        g, ms = methods(sc, a.pp)
        grp = sc.split("_")[0]
        imgs = {v: cv2.imread(str(CAP / f"multi_{grp}" / sc / f"{v}.png")) for v in VIEWS}
        for tag, nm, root, jp in ms:
            j = json.loads(jp.read_text())
            inst = j["instances"]
            cells = []
            for v in VIEWS:
                o = imgs[v].copy()
                nblob = 0
                for k, d in enumerate(inst):
                    mf = (d.get("masks") or {}).get(v) or []
                    acc = None
                    for f in mf:
                        m = cv2.imread(str(SAM / sc / v / "masks" / f), 0)
                        if m is None:
                            continue
                        b = m > 127
                        acc = b if acc is None else (acc | b)
                    if acc is None or not acc.any():
                        continue
                    nblob += 1
                    col = PAL[k % len(PAL)]
                    o[acc] = (0.40 * o[acc] + 0.60 * np.array(col)).astype(np.uint8)
                    c, _ = cv2.findContours(acc.astype(np.uint8), cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(o, c, -1, col, 3)
                    ys, xs = np.nonzero(acc)
                    cv2.putText(o, str(int(d["instance"])), (int(xs.mean()) - 12, int(ys.mean())),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
                o = cv2.resize(o, (640, 360))
                cv2.rectangle(o, (0, 0), (639, 28), (0, 0, 0), -1)
                cv2.putText(o, f"{v}   blobs={nblob}", (8, 21),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.rectangle(o, (0, 0), (639, 359), (40, 40, 40), 2)
                cells.append(o)
            img = np.vstack([np.hstack(cells[i * 4:(i + 1) * 4]) for i in range(3)])
            hdr = np.zeros((48, img.shape[1], 3), np.uint8)
            cv2.putText(hdr, f"{sc}   {nm}   instances={len(inst)}   root={root}",
                        (14, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
            out = Path(a.out_dir) / f"{tag}_{sc}.png"
            cv2.imwrite(str(out), np.vstack([hdr, img]))
            print(f"[存檔] {out.name}  instances={len(inst)}")


if __name__ == "__main__":
    main()
