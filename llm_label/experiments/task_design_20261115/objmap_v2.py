"""objmap_v2.py — §16.4：預測實例 → GT 物體 obj(k)（TASK_SPEC.md §16.4，使用者 2026-11-17 確認）。
算法逐行照 srp/stage2_instances/match_eval_v2.scene_stats（vis_index 純加總、各視角 IoU 加總 argmax、代表群＝voxel 最多），
只多回傳每個實例的 obj(k)／代表或碎片。斷言：本函式的 n_found/n_miss/n_extra/n_inst ＝ 直接呼叫 scene_stats 的結果。
沒有表面體素的實例：scene_stats 不看，這裡標 role="no_surface"（沒配到）。IoU 加總全為 0 的實例照原算法 argmax，另標 zero_iou=True。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import match_eval_v2 as ME        # noqa: E402

EVAL = REPO / "data" / "eval"


def objmap(inst_root, hull_root, sc):
    xp = EVAL / hull_root / sc / "vis_index_12v_v2.npz"
    Z = np.load(xp, allow_pickle=False)
    meta = json.loads(str(Z["build_meta"]))
    hz = np.load(EVAL / hull_root / sc / "hull.npz"); surf = hz["surface"]
    vox = np.array(np.nonzero(surf)).T; M = len(vox)
    if meta["hull_root"] != hull_root or int(Z["n_surf"]) != M:
        raise ValueError(f"{sc}: vis_index 與 hull 不符")
    labels = np.load(EVAL / inst_root / sc / "instances.npz")["labels"]
    labv = labels[tuple(vox.T)]
    ks = [int(k) for k in np.unique(labv) if k > 0]
    objs = [int(o) for o in Z["objs"]]
    onames = {int(o): str(n) for o, n in zip(Z["objs"], Z["obj_names"])}
    nV, nO = len(Z["views"]), len(objs)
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
    isum = IOU.sum(axis=1)
    obj_of = isum.argmax(axis=1)
    nvox = np.array([int((labv == k).sum()) for k in ks])
    S = defaultdict(list)
    for ki in range(len(ks)):
        S[objs[obj_of[ki]]].append(ki)
    short = lambda cid: onames[cid].split("_", 1)[-1]
    nong = [o for o in objs if short(o) not in ME.GEX]
    if len(nong) != len(objs):
        raise RuntimeError(f"{sc}: 有 GEX 物體（平衡資料集預期 0）")
    inst = {}
    found, miss, extra = [], [], 0
    for o in objs:
        lst = S.get(o, [])
        if not lst:
            miss.append(onames[o]); continue
        found.append(onames[o]); extra += len(lst) - 1
        rep = lst[int(np.argmax(nvox[lst]))]
        for ki in lst:
            inst[ks[ki]] = dict(obj=onames[o], role="rep" if ki == rep else "frag", iou_sum=float(isum[ki, objs.index(o)]),
                                zero_iou=bool(isum[ki].max() == 0))
    all_k = [int(k) for k in np.unique(labels) if k > 0]
    for k in all_k:
        if k not in inst:
            inst[k] = dict(obj=None, role="no_surface", iou_sum=None, zero_iou=None)
    ref = ME.scene_stats(inst_root, hull_root, sc)
    mine = dict(n_obj=len(objs), n_found=len(found), n_miss=len(miss), n_extra=extra, n_inst=len(ks))
    if any(ref[k] != v for k, v in mine.items()):
        raise RuntimeError(f"{sc}: 與 match_eval_v2.scene_stats 不同 {mine} vs { {k: ref[k] for k in mine} }")
    return dict(inst=inst, found=found, miss=miss, **mine)
