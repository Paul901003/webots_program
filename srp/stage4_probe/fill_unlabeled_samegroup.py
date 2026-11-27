#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""fill_unlabeled_samegroup.py — 把「可見但沒群號」的表面 voxel,指派給 26 鄰接且同語意群的實例(逐層往外長)。

★ 新檔(2026-11-26,使用者同意,用舊 hull/舊 clipidx)。唯讀上游,只寫新 root。不改任何既有檔。
拿什麼:
  分群    data/eval/<IN_ROOT>_{g}/<場>/instances.npz(labels)+ instances.json(mask_clusters、instances[].masks)
          預設 IN_ROOT = srp_hull_semclusterMKks_r640_am1(MVS 標記 + 保留小碎塊版)
  索引    data/eval/srp_voxel_clipidx_am1/<場>/clipidx.npz(e_v/e_p/e_m/e_first/e_feat_ok;舊 hull 上建)
  hull    data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz(surface;表面 voxel 順序 = np.nonzero(surface))
  遮罩檔名 data/eval/mobilesamv2_fast/<場>/<視角>/masks/mask_*.png(sorted,= e_m 的列號)
做什麼:
  1. 每個可見表面 voxel 的「自己的語意群」:對它的每筆 (視角, 遮罩),若遮罩在 mask_clusters 中有語意群 gid,
     該 gid 得 e_first 票(= 該遮罩是「第一張」的像素數;需 e_feat_ok)。取最高票 gid。
     ⚠ 與分群程式投票的差別:分群是 footprint + 1/距離 加權;這裡只用像素數,未加權(簡化,寫明)。
  2. 每個實例的語意群 = 其來源遮罩(instances[].masks)在 mask_clusters 的 gid(一實例的來源遮罩都同 gid,斷言)。
  3. 逐層長:候選 = 沒群號、且有自己語意群的可見表面 voxel。每一層,候選若 26 鄰接到「同語意群」的已有群號 voxel,
     就給它鄰接數最多的那個實例(同層同時指派);新指派的下一層可繼續長。長到沒有新指派為止。長不到的維持 0。
  4. 不可見的表面 voxel、內部 voxel:不處理。
一致性檢查(raise):原本有群號的 voxel 完全不變;新群號只出現在原本 label 0 的可見表面 voxel;clipidx n_surf 與 hull 相符。
輸出:data/eval/<IN_ROOT>Fill_{g}/<場>/instances.npz(labels、fill_mask、grid_min、voxel_size、build_meta)
用法:./fill_unlabeled_samegroup.py <場景清單檔>
"""
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EVAL = REPO / "data" / "eval"
IN_ROOT = os.environ.get("IN_ROOT", "srp_hull_semclusterMKks_r640_am1")
OUT_ROOT = IN_ROOT + "Fill"
HULL = "srp_hull_mv2_v12_am1"; CLIP = "srp_voxel_clipidx_am1"; SAM = "mobilesamv2_fast"
OFFS = np.array([o for o in product((-1, 0, 1), repeat=3) if o != (0, 0, 0)])


def process(sc):
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    iz = np.load(EVAL / f"{IN_ROOT}_{g}" / sc / "instances.npz"); lab0 = iz["labels"].astype(np.int32)
    ij = json.load(open(EVAL / f"{IN_ROOT}_{g}" / sc / "instances.json"))
    mc = ij["mask_clusters"]
    hz = np.load(EVAL / HULL / sc / "hull.npz"); vox = np.array(np.nonzero(hz["surface"])).T
    cz = np.load(EVAL / CLIP / sc / "clipidx.npz")
    if int(cz["n_surf"]) != len(vox):
        raise ValueError(f"{sc}: clipidx n_surf {int(cz['n_surf'])} != hull 表面 {len(vox)}")
    views = [str(v) for v in cz["views"]]
    names = {vi: [q.name for q in sorted((EVAL / SAM / sc / vw / "masks").glob("mask_*.png"))] for vi, vw in enumerate(views)}
    # 1. 每個可見表面 voxel 的語意群票
    votes = {}
    ok = (cz["e_first"] > 0) & cz["e_feat_ok"]
    for v, p, m, w in zip(cz["e_v"][ok], cz["e_p"][ok], cz["e_m"][ok], cz["e_first"][ok]):
        gid = mc.get(views[int(v)], {}).get(names[int(v)][int(m)])
        if gid is None:
            continue
        votes.setdefault(int(p), Counter())[int(gid)] += int(w)
    own = {p: c.most_common(1)[0][0] for p, c in votes.items()}
    # 2. 實例語意群
    igid = {}
    for inst in ij["instances"]:
        gs = {mc[vw][f] for vw, fs in inst["masks"].items() for f in fs}
        if len(gs) != 1:
            raise AssertionError(f"{sc}: 實例 {inst['instance']} 來源遮罩語意群不唯一 {gs}")
        igid[inst["instance"]] = gs.pop()
    gid_of = np.full(lab0.max() + 1, -1, np.int64)
    for i, gg in igid.items():
        gid_of[i] = gg
    # 3. 逐層長
    lab = lab0.copy(); sh = np.array(lab.shape)
    cand = np.array([p for p in own if lab0[tuple(vox[p])] == 0], np.int64)
    cg = np.array([own[p] for p in cand], np.int64) if len(cand) else np.zeros(0, np.int64)
    layers = 0
    while len(cand):
        C = vox[cand]; N = C[:, None, :] + OFFS[None]                    # (n,26,3)
        inb = np.all((N >= 0) & (N < sh), axis=2)
        Nl = np.zeros(inb.shape, np.int64); Nl[inb] = lab[tuple(N[inb].T)]
        same = (Nl > 0) & (gid_of[Nl] == cg[:, None])
        Nl[~same] = 0
        hit = same.any(1)
        if not hit.any():
            break
        newl = np.array([Counter(r[r > 0]).most_common(1)[0][0] for r in Nl[hit]])
        lab[tuple(C[hit].T)] = newl
        cand, cg = cand[~hit], cg[~hit]; layers += 1
    changed = lab != lab0
    if (lab0[changed] != 0).any():
        raise AssertionError(f"{sc}: 原有群號被改")
    vis_mask = np.zeros(lab.shape, bool)
    if own:
        vis_mask[tuple(vox[list(own)].T)] = True
    if (changed & ~vis_mask).any():
        raise AssertionError(f"{sc}: 指派到非可見表面 voxel")
    out = EVAL / f"{OUT_ROOT}_{g}" / sc; out.mkdir(parents=True, exist_ok=True)
    meta = dict(script="fill_unlabeled_samegroup.py", when=datetime.now().isoformat(timespec="seconds"), in_root=f"{IN_ROOT}_{g}",
                hull_root=HULL, clipidx_root=CLIP, sam_root=SAM, vote="e_first 像素數(未加權)", adjacency="26",
                n_visible_with_vote=len(own), n_filled=int(changed.sum()), n_left=int(len(cand)), layers=layers)
    np.savez_compressed(out / "instances.npz", labels=lab, fill_mask=changed, grid_min=iz["grid_min"], voxel_size=iz["voxel_size"],
                        build_meta=json.dumps(meta, ensure_ascii=False))
    return meta


def main():
    scenes = Path(sys.argv[1]).read_text().split(); n = 0
    for sc in scenes:
        m = process(sc); n += 1
        print(sc, "補", m["n_filled"], "剩", m["n_left"], "層", m["layers"], flush=True)
    assert n == len(scenes)
    print(f"done {n} 場")


if __name__ == "__main__":
    main()
