#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_zbuffer_occluder.py — 「某 voxel 在某視角看不看得到」三種判法的對錯:現行 z-buffer(全部 occupancy 當遮擋)vs MVS 深度。

★ 新檔(2026-11-28,使用者同意規格)。唯讀;寫本目錄 RESULT_zbuffer_occluder[_n<N>].md。
受測 voxel:v4 上游語意群 srp_hull_semclusterMKks_r640f16_am1_{g} 有群號的表面 voxel(全部經 MVS 標記)。
參考答案(診斷用、管線不可用):z-buffer 只用「GT 網格內」的 occupancy voxel 當遮擋物(occupancy ∩ owner≥1;
  owner = srp_hull_meshowner_am1)→ 真實 voxel 是否最前。鬼影 voxel 的正確答案一律「看不到」。
判法 1(現行):CG.zbuffer_visible,遮擋物 = hull 全部 occupancy(含未標記鬼影)。
判法 3(MVS):該視角 MVS 深度在物體遮罩內反投影的點落進這個 voxel(同 mvs_confirm_hull.py 的「此視角支持」,只落點 voxel,
  r640_dr float16;遮罩 = kept_object_masks 聯集 − 手臂剪影)。與 MVS 標記同一份資訊、同一判準,不另設容差。
指標(逐 voxel×視角):真實 voxel:參考看得到的次數、判法漏判(參考看得到、判法看不到)、判法多判(判法看得到、參考看不到);
  鬼影 voxel:判法判成看得到的次數。
用法:diag_zbuffer_occluder.py [N 場,等距抽樣;預設 100]
"""
import json, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np, cv2
H = Path(__file__).resolve().parent; R = H.parents[1]; EV = R / "data" / "eval"
sys.path[:0] = [str(R / "srp" / "io"), str(R / "srp" / "stage2_instances")]
import camera as cam, masks as MK, viewpoints as VP   # noqa: E402
import cg_associate as CG                              # noqa: E402
CAP = R / "data" / "captures_fast"; WANT = set(VP.selected_view_names(12)); NLIM = int(sys.argv[1]) if len(sys.argv) > 1 else 100


def front(oP, occ2v, C, Rb, W, Hh, vs, M):
    va = CG.zbuffer_visible(oP, C, Rb, W, Hh, vs)
    vis = np.zeros(M, bool); k = va >= 0; idx = occ2v[va[k]]; vis[idx[idx >= 0]] = True
    return vis


def scene(sc):
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    hz = np.load(EV / "srp_hull_mv2_v12_am1" / sc / "hull.npz"); occ = hz["occupancy"].astype(bool); gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"])
    oz = np.load(EV / "srp_hull_meshowner_am1" / sc / "owner.npz"); owner = oz["owner"]
    vox = np.array(np.nonzero(base > 0)).T; M = len(vox); grid = np.full(occ.shape, -1, np.int64); grid[tuple(vox.T)] = np.arange(M)
    real = owner[tuple(vox.T)] >= 1
    ov = np.array(np.nonzero(occ)).T; oP = gm + (ov + 0.5) * vs; o2v = grid[tuple(ov.T)]
    rsel = owner[tuple(ov.T)] >= 1; rP = oP[rsel]; r2v = o2v[rsel]
    mdir = EV / "mvsanywhere" / sc / "r640_dr"; meta = json.loads((mdir / "meta.json").read_text()); H0, W0 = meta["input_hw"]
    sdir = CAP / f"multi_{sc.split('_')[0]}" / sc
    c = Counter(); nv = 0
    for v in meta["views"]:
        if v not in WANT: continue
        nv += 1; C, Rb = cam.load_pose(sdir / f"{v}_pose.json")
        ref = front(rP, r2v, C, Rb, W0, H0, vs, M) & real
        m1 = front(oP, o2v, C, Rb, W0, H0, vs, M)
        d = np.load(mdir / f"depth_{v}.npz")["depth"].astype(np.float32); Hd, Wd = d.shape
        fg = np.zeros((H0, W0), bool)
        for b, _ in MK.kept_object_masks(EV / "mobilesamv2_fast" / sc / v): fg |= b
        ap = EV / "srp_arm_masks" / sc / f"{v}_arm.png"
        if ap.is_file(): fg &= ~(cv2.imread(str(ap), 0) > 127)
        if (Hd, Wd) != (H0, W0): fg = cv2.resize(fg.astype(np.uint8), (Wd, Hd), interpolation=cv2.INTER_NEAREST).astype(bool)
        ok = fg & np.isfinite(d) & (d > 0)
        Rw, t = cam.pose_to_w2c(C, Rb); K = cam.intrinsics(W0, H0); K[0] *= Wd / W0; K[1] *= Hd / H0
        yy, xx = np.nonzero(ok); z = d[yy, xx]
        Xc = np.stack([(xx + 0.5 - K[0, 2]) / K[0, 0] * z, (yy + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1); Pw = (Xc - t) @ Rw
        ix = np.floor((Pw - gm) / vs).astype(int); inb = np.all((ix >= 0) & (ix < np.array(occ.shape)), 1); ix = ix[inb]
        hv = grid[tuple(ix.T)]; m3 = np.zeros(M, bool); m3[hv[hv >= 0]] = True
        c["真實voxel×視角"] += int(real.sum()); c["參考看得到"] += int(ref.sum())
        for nm, mm in (("現行zbuffer", m1), ("MVS深度", m3)):
            c[nm + "_漏判"] += int((ref & ~mm).sum()); c[nm + "_多判"] += int((real & mm & ~ref).sum()); c[nm + "_鬼影判看得到"] += int((~real & mm).sum())
        c["鬼影voxel×視角"] += int((~real).sum())
    if nv != 12: raise AssertionError(f"{sc}: 視角 {nv} != 12")
    return g, c


S = (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split(); S = S[::max(1, len(S) // NLIM)][:NLIM]
A = defaultdict(Counter)
for sc in S:
    g, c = scene(sc); A[g] += c; A[g]["場"] += 1
L = ["# 「看不看得到」三種判法:現行 z-buffer vs MVS 深度(參考 = 只用 GT 網格內 voxel 遮擋)\n",
     f"- 產生:`srp/stage4_probe/diag_zbuffer_occluder.py {NLIM}`,{datetime.now().isoformat(timespec='seconds')};{len(S)} 場等距抽樣;受測 = v4 上游有群號的表面 voxel(皆經 MVS 標記)× 12 視角。",
     "- 漏判 = 參考看得到、判法看不到(真實 voxel 少了觀察);多判 = 判法看得到、參考看不到(背面/被擋卻當看得到);鬼影判看得到 = 鬼影 voxel 被當成看得到(鬼影正確答案一律看不到)。",
     "- 漏判率分母 = 參考看得到;多判率分母 = 真實 voxel×視角 − 參考看得到;鬼影率分母 = 鬼影 voxel×視角。\n",
     "| 組 | 場 | 真實voxel×視角 | 參考看得到 | 判法 | 漏判 | 漏判率 | 多判 | 多判率 | 鬼影voxel×視角 | 鬼影判看得到 | 鬼影率 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    a = A[g]; notv = a["真實voxel×視角"] - a["參考看得到"]
    for nm in ("現行zbuffer", "MVS深度"):
        L.append(f"| {g} | {a['場']} | {a['真實voxel×視角']} | {a['參考看得到']} | {nm} | {a[nm+'_漏判']} | {a[nm+'_漏判']/max(a['參考看得到'],1):.1%} | {a[nm+'_多判']} | {a[nm+'_多判']/max(notv,1):.1%} | {a['鬼影voxel×視角']} | {a[nm+'_鬼影判看得到']} | {a[nm+'_鬼影判看得到']/max(a['鬼影voxel×視角'],1):.1%} |")
out = H / f"RESULT_zbuffer_occluder{'' if NLIM == 4350 else '_n' + str(NLIM)}.md"; out.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
