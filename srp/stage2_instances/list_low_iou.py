#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""list_low_iou.py — 列出 match_eval 中「代表群 IoU 很低」的逐物體案例。

★ 新檔,不改 match_eval.py。動機:match_eval 的 RESULT 只印代表群 IoU 的分佈統計
  (min 0.000、<0.1 佔 1.05%),看不出是哪些物體。使用者 2026-09-25 指示
  「跑完整個評估結果真的有出現 iou 很小再跟我討論」—— 本檔就是把那些案例撈出來。

對應邏輯與 match_eval.scene_stats 完全相同(直接 import,不重寫):
  obj(k) = argmax_o Σ_v IoU(重投影可見遮罩[k,v], GT modal[o,v]);代表群 = voxel 最多者。
差別:額外輸出【物體名 ↔ 代表群 IoU ↔ 代表群 voxel 數 ↔ 該物體有幾群】。

輸出(僅印 + 選擇性存 CSV): scene, obj, rep_iou, rep_nvox, n_group, n_view_visible
用法: ./list_low_iou.py --inst-root srp_hull_divB_t50_reNNfpSd_am1 [--thr 0.1] [--csv out.csv]
"""
import argparse
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(HERE))
EVAL = REPO / "data" / "eval"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}


def per_obj(inst_root, hull_root, sc):
    hp = EVAL / hull_root / sc / "hull.npz"
    ip = EVAL / inst_root / sc / "instances.npz"
    xp = EVAL / hull_root / sc / "vis_index_12v.npz"
    if not (hp.is_file() and ip.is_file() and xp.is_file()):
        return []
    Z = np.load(xp, allow_pickle=False)
    meta = json.loads(str(Z["build_meta"]))
    surf = np.load(hp)["surface"]
    vox = np.array(np.nonzero(surf)).T; M = len(vox)
    if meta["hull_root"] != hull_root or int(Z["n_surf"]) != M:      # fail loud
        raise ValueError(f"{sc}: vis_index 與 hull 不符")
    labv = np.load(ip)["labels"][tuple(vox.T)]
    ks = [int(k) for k in np.unique(labv) if k > 0]
    objs = [str(o) for o in Z["objs"]]
    nV, nO = len(Z["views"]), len(objs)
    if not ks or nO == 0:
        return []
    kpos = {k: i for i, k in enumerate(ks)}
    grp = np.full(M, -1, np.int32)
    for k in ks:
        grp[labv == k] = kpos[k]
    A = np.zeros((len(ks), nV))
    t = grp[Z["tot_p"]] >= 0
    np.add.at(A, (grp[Z["tot_p"]][t], Z["tot_v"][t]), Z["tot_c"][t])
    I = np.zeros((len(ks), nV, nO))
    g = grp[Z["gtc_p"]] >= 0
    np.add.at(I, (grp[Z["gtc_p"]][g], Z["gtc_v"][g], Z["gtc_o"][g]), Z["gtc_c"][g])
    G = Z["gtarea"].astype(np.float64)[None, :, :]
    U = A[:, :, None] + G - I
    IOU = np.where(U > 0, I / np.maximum(U, 1e-9), 0.0)
    obj_of = IOU.sum(axis=1).argmax(axis=1)
    nvox = np.array([int((labv == k).sum()) for k in ks])
    S = defaultdict(list)
    for ki in range(len(ks)):
        S[objs[obj_of[ki]]].append(ki)
    out = []
    for o in objs:
        if o in GEX:
            continue
        lst = S.get(o, [])
        oi = objs.index(o)
        v_has = Z["gtarea"][:, oi] > 0
        if not lst:
            out.append(dict(scene=sc, obj=o, rep_iou=None, rep_nvox=0, n_group=0,
                            n_view_visible=int(v_has.sum()), gt_area_tot=int(Z["gtarea"][:, oi].sum())))
            continue
        rep = lst[int(np.argmax(nvox[lst]))]
        out.append(dict(scene=sc, obj=o,
                        rep_iou=float(IOU[rep, v_has, oi].mean()) if v_has.any() else 0.0,
                        rep_nvox=int(nvox[rep]), n_group=len(lst),
                        n_view_visible=int(v_has.sum()), gt_area_tot=int(Z["gtarea"][:, oi].sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst-root", required=True)
    ap.add_argument("--hull-root", default="srp_hull_mv2_v12_am1")
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    scenes = sorted(Path(p).parent.name for p in
                    glob.glob(str(EVAL / a.inst_root / "*_scene*" / "instances.npz")))
    scenes = [s for s in scenes if not s.startswith("n1_")]
    rows = []
    for sc in scenes:
        rows += per_obj(a.inst_root, a.hull_root, sc)
    found = [r for r in rows if r["rep_iou"] is not None]
    miss = [r for r in rows if r["rep_iou"] is None]
    low = sorted([r for r in found if r["rep_iou"] < a.thr], key=lambda r: r["rep_iou"])
    print(f"root={a.inst_root}  場數={len(scenes)}  GT物體(排GEX)={len(rows)}  "
          f"找到={len(found)}  沒找到={len(miss)}")
    print(f"代表群 IoU < {a.thr} 的物體:{len(low)} 個 ({len(low)/max(len(found),1)*100:.2f}%)\n")
    print(f"{'場景':20s} {'物體':24s} {'代表群IoU':>9s} {'代表群voxel':>11s} {'群數':>4s} {'可見視角':>8s} {'GT像素總數':>10s}")
    print("-" * 95)
    for r in low:
        print(f"{r['scene']:20s} {r['obj']:24s} {r['rep_iou']:9.4f} {r['rep_nvox']:11d} "
              f"{r['n_group']:4d} {r['n_view_visible']:8d} {r['gt_area_tot']:10d}")
    if miss:
        print(f"\n【沒找到】{len(miss)} 個:")
        for r in miss:
            print(f"  {r['scene']:20s} {r['obj']:24s} 可見視角={r['n_view_visible']} "
                  f"GT像素總數={r['gt_area_tot']}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\n[存檔] {a.csv}  {len(rows)} 列")


if __name__ == "__main__":
    main()
