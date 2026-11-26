#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""viz_merge_masks.py — 同一場、同一組 12 視角,比較四種合併結果的【2D 遮罩歸屬】。

★ 新檔(2026-10-12)。唯讀。不覆蓋 viz_merge_compare.py(那支畫的是體素投影)。

畫的是 instances.json 的 `instances[i]["masks"]`:每個最終實例在各視角對應哪些 SAM 遮罩。
同一個實例在 12 個視角**同色**;遮罩上標實例編號。

四列唯一的變因是合併方法:同一 hull(srp_hull_mv2_v12_am1)、同一份語意群、同一組 A-3 12 視角。
用法: ./srp/stage4_probe/viz_merge_masks.py <scene> [...] [--pp 90] [--out-dir DIR]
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


def roots(scene, pp):
    g = "stkb" if scene.startswith("stkb") else ("occb" if scene.startswith("occb") else "nb")
    pre = "" if g == "stkb" else g
    hand = {"stkb": "srp_hull_divB_t60_FULL99", "occb": "srp_hull_divB_t60_occbSP99",
            "nb": "srp_hull_divB_t60_nbSP99"}[g]
    want = [("semcluster (no merge)", f"srp_hull_semcluster_reNNfpSd_am1_{g}"),
            ("hand-rule SPAN0.99 th0.60", hand),
            (f"GBM19 p0.{pp}", f"srp_hull_divB_t101_{pre}SC19{pp}"),
            (f"GNN p0.{pp}", f"srp_hull_divB_t101_{pre}GNL3{pp}")]
    out = []
    for nm, r in want:
        p = E / r / scene / "instances.json"
        if not p.is_file() and g == "stkb":
            p2 = E / (r + "X") / scene / "instances.json"
            if p2.is_file():
                p = p2
        if not p.is_file():
            raise SystemExit(f"[FAIL] 缺 {p}")
        out.append((nm, p))
    return g, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--pp", type=int, default=90)
    ap.add_argument("--out-dir", default="/home/cho/.claude/jobs/341444f0/tmp")
    a = ap.parse_args()
    for sc in a.scenes:
        g, rs = roots(sc, a.pp)
        grp = sc.split("_")[0]
        imgs = {v: cv2.imread(str(CAP / f"multi_{grp}" / sc / f"{v}.png")) for v in VIEWS}
        rows = []
        for nm, jp in rs:
            j = json.loads(jp.read_text())
            inst = j["instances"]
            rng = np.random.default_rng(5)
            pal = {int(d["instance"]): rng.integers(70, 255, 3).tolist() for d in inst}
            byview = {v: [] for v in VIEWS}
            for d in inst:
                for v, ms in (d.get("masks") or {}).items():
                    if v in byview:
                        byview[v] += [(int(d["instance"]), m) for m in ms]
            cells = []
            for v in VIEWS:
                o = imgs[v].copy()
                for iid, mf in byview[v]:
                    mp = SAM / sc / v / "masks" / mf
                    m = cv2.imread(str(mp), 0)
                    if m is None:
                        continue
                    b = m > 127
                    col = pal[iid]
                    o[b] = (0.40 * o[b] + 0.60 * np.array(col)).astype(np.uint8)
                    c, _ = cv2.findContours(b.astype(np.uint8), cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(o, c, -1, col, 2)
                    ys, xs = np.nonzero(b)
                    cv2.putText(o, str(iid), (int(xs.mean()) - 8, int(ys.mean())),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
                nmask = len(byview[v])
                o = cv2.resize(o, (520, 293))
                cv2.rectangle(o, (0, 0), (519, 24), (0, 0, 0), -1)
                cv2.putText(o, f"{v}  masks={nmask}", (6, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
                cv2.rectangle(o, (0, 0), (519, 292), (40, 40, 40), 1)
                cells.append(o)
            band = np.zeros((34, 520 * 12, 3), np.uint8)
            cv2.putText(band, f"{nm}   instances={len(inst)}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            rows += [band, np.hstack(cells)]
        img = np.vstack(rows)
        hdr = np.zeros((44, img.shape[1], 3), np.uint8)
        cv2.putText(hdr, f"{sc}   same color = same instance across all 12 views",
                    (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        out = Path(a.out_dir) / f"maskinst_{sc}.png"
        cv2.imwrite(str(out), np.vstack([hdr, img]))
        print(f"[存檔] {out}")


if __name__ == "__main__":
    main()
