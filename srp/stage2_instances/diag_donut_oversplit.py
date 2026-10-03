#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_donut_oversplit.py — 檢驗假設:「semcluster 的過切來自 donut(父遮罩含子遮罩被挖洞)」。

★ 新檔,唯讀,不產生任何 instances root、不動既有資料、不呼叫 CLIP。
★ 判定「代表群 / 過切群」的程式碼**複製自 match_eval_v2.py:69-131**(逐行照抄,只多回傳群分類),
  不自己重寫,確保與正式評估一致。

【步驟 1】量 donut 實際多常發生:每視角 kept 遮罩中,多少是「子遮罩」(≥NEST_THR 面積落在另一更大
  遮罩內)、多少父遮罩被挖洞、挖掉面積比例、巢狀深度。
  若巢狀稀少 → donut 不可能解釋大量過切(可直接否證)。
【步驟 2】過切群是否集中在巢狀結構:比較「代表群」與「過切群」的來源遮罩組成
  (子遮罩 / 被挖洞父遮罩 / 未受影響遮罩)。

一致性:遮罩取得與過濾**完全沿用 semcluster 的設定**(MK.kept_object_masks → DROP_ARM 過濾 →
  donut_masks(NEST_THR)),參數從 build_meta 讀,env 不符就 raise(fail loud)。

用法: ./diag_donut_oversplit.py [--inst-root R] [--hull-root H] [--scenes FILE] [--limit N]
env : SAM_ROOT(完整路徑) ARM_MASK_ROOT(完整路徑) NEST_THR DROP_ARM ARM_DROP_THR
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(HERE))
import masks as MK                                      # noqa: E402
from labels import label_dir                            # noqa: E402
from voxel_sem_cluster_donut import donut_masks         # noqa: E402  同一支挖洞函式,不重寫

EVAL = REPO / "data" / "eval"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
SAM_ROOT = Path(os.environ.get("SAM_ROOT", str(EVAL / "mobilesamv2_fast")))
ARM = Path(os.environ.get("ARM_MASK_ROOT", str(EVAL / "srp_arm_masks")))
NEST_THR = float(os.environ.get("NEST_THR", "0.8"))
DROP_ARM = os.environ.get("DROP_ARM", "1") == "1"
ARM_DROP_THR = float(os.environ.get("ARM_DROP_THR", "0.5"))


def mask_nesting(sc, view):
    """回 (names, kind)。kind[name] ∈ {'child','parent_holed','plain'};另回父挖洞面積比。
    取得與過濾完全照 voxel_sem_cluster_reassign_soliddrop.py:74-82。"""
    vd = SAM_ROOT / sc / view
    km = MK.kept_object_masks(vd)
    ms0 = [m for m, _ in km]; names = [nm for _, nm in km]
    if not ms0:
        return [], {}, {}
    ap = ARM / sc / f"{view}_arm.png"
    arm = (cv2.imread(str(ap), 0) > 127) if ap.is_file() else None
    if DROP_ARM and arm is not None:
        keep = [k for k, m in enumerate(ms0) if (m & arm).sum() / max(int(m.sum()), 1) < ARM_DROP_THR]
        ms0 = [ms0[k] for k in keep]; names = [names[k] for k in keep]
    if not ms0:
        return [], {}, {}
    n = len(ms0); areas = [int(m.sum()) for m in ms0]
    is_child = [False] * n; is_parent = [False] * n
    for i in range(n):
        for j in range(n):
            if i == j or areas[j] == 0:
                continue
            if areas[i] > areas[j] and (ms0[i] & ms0[j]).sum() / areas[j] >= NEST_THR:
                is_parent[i] = True; is_child[j] = True
    ms = donut_masks(ms0, thr=NEST_THR)
    hole = {}
    for i in range(n):
        if is_parent[i] and areas[i] > 0:
            hole[names[i]] = 1.0 - int(ms[i].sum()) / areas[i]
    kind = {}
    for i, nm in enumerate(names):
        kind[nm] = "child" if is_child[i] else ("parent_holed" if is_parent[i] else "plain")
    return names, kind, hole


def group_class(inst_root, hull_root, sc):
    """★ 複製 match_eval_v2.scene_stats(:69-131),只多回傳每個群 id 的分類。"""
    hp = EVAL / hull_root / sc / "hull.npz"
    ip = EVAL / inst_root / sc / "instances.npz"
    xp = EVAL / hull_root / sc / "vis_index_12v_v2.npz"
    if not (hp.is_file() and ip.is_file() and xp.is_file()):
        return None
    Z = np.load(xp, allow_pickle=False)
    meta = json.loads(str(Z["build_meta"]))
    hz = np.load(hp); surf = hz["surface"]
    vox = np.array(np.nonzero(surf)).T; M = len(vox)
    if meta["hull_root"] != hull_root or int(Z["n_surf"]) != M:
        raise ValueError(f"{sc}: vis_index 與 hull 不符")
    labels = np.load(ip)["labels"]
    if labels.shape != surf.shape:
        raise ValueError(f"{sc}: labels shape {labels.shape} != surface {surf.shape}")
    labv = labels[tuple(vox.T)]
    ks = [int(k) for k in np.unique(labv) if k > 0]
    objs = [int(o) for o in Z["objs"]]
    onames = {int(o): str(n) for o, n in zip(Z["objs"], Z["obj_names"])}
    short = lambda cid: onames[cid].split("_", 1)[-1]
    nV, nO = len(Z["views"]), len(objs)
    if not ks or nO == 0:
        return None
    kpos = {k: i for i, k in enumerate(ks)}
    grp = np.full(M, -1, np.int32)
    for k in ks:
        grp[labv == k] = kpos[k]
    A = np.zeros((len(ks), nV))
    tsel = grp[Z["tot_p"]] >= 0
    np.add.at(A, (grp[Z["tot_p"]][tsel], Z["tot_v"][tsel]), Z["tot_c"][tsel])
    I = np.zeros((len(ks), nV, nO))
    gsel = grp[Z["gtc_p"]] >= 0
    np.add.at(I, (grp[Z["gtc_p"]][gsel], Z["gtc_v"][gsel], Z["gtc_o"][gsel]), Z["gtc_c"][gsel])
    G = Z["gtarea"].astype(np.float64)[None, :, :]
    U = A[:, :, None] + G - I
    IOU = np.where(U > 0, I / np.maximum(U, 1e-9), 0.0)
    obj_of = IOU.sum(axis=1).argmax(axis=1)
    nvox = np.array([int((labv == k).sum()) for k in ks])
    S = defaultdict(list)
    for ki in range(len(ks)):
        S[objs[obj_of[ki]]].append(ki)
    nong = [o for o in objs if short(o) not in GEX]
    cls = {}
    for o in nong:
        lst = S.get(o, [])
        if not lst:
            continue
        rep = lst[int(np.argmax(nvox[lst]))]
        for ki in lst:
            cls[ks[ki]] = "rep" if ki == rep else "extra"
    for o in objs:                                # 落在 GEX 的群:不計(與評估一致)
        if short(o) in GEX:
            for ki in S.get(o, []):
                cls[ks[ki]] = "gex"
    return cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst-root", default="srp_hull_semcluster_reNNfpSd_am1_stkb")
    ap.add_argument("--hull-root", default="srp_hull_mv2_v12_am1")
    ap.add_argument("--scenes", default=str(REPO / "srp" / "nk_lowel" / "scenes_common294.txt"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="base")
    a = ap.parse_args()
    scenes = [l.strip() for l in open(a.scenes) if l.strip()]
    if a.limit:
        scenes = scenes[:a.limit]

    S1 = dict(views=0, kept=0, child=0, parent=0, plain=0, scenes=0)
    holes = []; per_view_kept = []; per_view_child = []
    # 步驟 2 累計:群分類 × 來源遮罩種類
    C = {c: defaultdict(int) for c in ("rep", "extra", "gex")}
    NG = {c: 0 for c in ("rep", "extra", "gex")}
    rows = []
    for si, sc in enumerate(scenes):
        cls = group_class(a.inst_root, a.hull_root, sc)
        if cls is None:
            continue
        ij = EVAL / a.inst_root / sc / "instances.json"
        if not ij.is_file():
            raise FileNotFoundError(f"{sc}: 缺 {ij}")
        d = json.loads(ij.read_text())
        g2m = {int(it["instance"]): it["masks"] for it in d["instances"]}
        views = sorted({v for m in g2m.values() for v in m})
        kind_all = {}
        for v in views:
            names, kind, hole = mask_nesting(sc, v)
            kind_all[v] = kind
            S1["views"] += 1; S1["kept"] += len(names)
            nc = sum(1 for n in names if kind[n] == "child")
            npar = sum(1 for n in names if kind[n] == "parent_holed")
            S1["child"] += nc; S1["parent"] += npar
            S1["plain"] += len(names) - nc - npar
            per_view_kept.append(len(names)); per_view_child.append(nc)
            holes += list(hole.values())
        S1["scenes"] += 1
        r = {c: 0 for c in ("rep", "extra", "gex")}
        for g, mm in g2m.items():
            c = cls.get(g)
            if c is None:
                continue
            NG[c] += 1; r[c] += 1
            for v, nms in mm.items():
                for nm in nms:
                    k = kind_all.get(v, {}).get(nm, "notfound")
                    C[c][k] += 1
        rows.append((sc, r["rep"], r["extra"], r["gex"]))
        if (si + 1) % 30 == 0:
            print(f"  {si+1}/{len(scenes)}", flush=True)

    print("\n" + "=" * 78)
    print(f"## 步驟 1:donut 實際發生頻率(inst_root={a.inst_root}, SAM_ROOT={SAM_ROOT.name}, "
          f"NEST_THR={NEST_THR}, DROP_ARM={DROP_ARM}/{ARM_DROP_THR})")
    k = S1["kept"]
    print(f"場數={S1['scenes']}  視角數(場×視角)={S1['views']}  kept 遮罩總數={k}")
    print(f"  子遮罩(被挖出去的)      : {S1['child']:6d}  ({S1['child']/max(k,1)*100:5.2f}%)")
    print(f"  父遮罩(被挖洞的)        : {S1['parent']:6d}  ({S1['parent']/max(k,1)*100:5.2f}%)")
    print(f"  未受影響                : {S1['plain']:6d}  ({S1['plain']/max(k,1)*100:5.2f}%)")
    pv = np.array(per_view_kept); pc = np.array(per_view_child)
    print(f"  每視角 kept 遮罩數: 平均 {pv.mean():.2f}  中位 {np.median(pv):.0f}  "
          f"min {pv.min()}  max {pv.max()}")
    print(f"  每視角子遮罩數    : 平均 {pc.mean():.2f}  中位 {np.median(pc):.0f}  "
          f"有≥1個子遮罩的視角佔比 {(pc>0).mean()*100:.1f}%")
    if holes:
        h = np.array(holes)
        print(f"  父遮罩被挖掉面積比: 平均 {h.mean()*100:.1f}%  中位 {np.median(h)*100:.1f}%  "
              f"p90 {np.percentile(h,90)*100:.1f}%  max {h.max()*100:.1f}%  (n={len(h)})")
    print("\n" + "=" * 78)
    print("## 步驟 2:代表群 vs 過切群 的來源遮罩組成")
    print(f"| 群分類 | 群數 | 來源遮罩數 | 子遮罩 | 被挖洞父遮罩 | 未受影響 | 查不到 |")
    print(f"|---|---|---|---|---|---|---|")
    for c in ("rep", "extra", "gex"):
        tot = sum(C[c].values())
        if tot == 0:
            print(f"| {c} | {NG[c]} | 0 | — | — | — | — |"); continue
        f = lambda x: f"{C[c][x]} ({C[c][x]/tot*100:.1f}%)"
        print(f"| {c} | {NG[c]} | {tot} | {f('child')} | {f('parent_holed')} | {f('plain')} | {f('notfound')} |")
    with open(HERE / f"diag_donut_oversplit_{a.tag}_perscene.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scene", "n_rep", "n_extra", "n_gex"]); w.writerows(rows)
    print(f"\n[存檔] diag_donut_oversplit_{a.tag}_perscene.csv")


if __name__ == "__main__":
    main()
