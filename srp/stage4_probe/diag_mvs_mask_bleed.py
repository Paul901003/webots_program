#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_mvs_mask_bleed.py — (函式複製自 diag_allview_mask_rule_mvssurf_strict.py,原檔不改)嚴格 B2 下仍相連的跨物體相鄰對:
  在可比較視角拿到的那張遮罩「屬於哪個物體」(= 該視角落進此遮罩的點所在 voxel 的 GT 歸屬多數)。
原說明: (複製自 diag_allview_mask_rule_mvssurf.py,原檔不改)B 改成嚴格版:
  26 相鄰兩 voxel 只有在「可比較視角(兩端都有遮罩號)≥ k 個、且全部遮罩號相同」才相連,其餘一律切開(k = 1、2)。
原說明: (複製自 diag_allview_mask_rule_mvs.py,原檔不改)voxel 集合改成【MVS 修正殼】srp_hull_mvssurf_r640f16_am1;
  並排三種分群:現行語意分群(原殼)、做法 A(srp_hull_semclusterMVSS_r640f16_am1_{g},修正殼+MVS 投票)、做法 B(修正殼+每視角同遮罩規則)。
原說明: (複製自 diag_allview_mask_rule.py,原檔不改)**一致標準版**:voxel 在各視角的遮罩改由 MVS 決定(不用 z-buffer)。
  voxel 在視角 v 的遮罩 = 視角 v 的 MVS 深度點(r640_dr float16,同 mvs_confirm_hull 落點規則)落進此 voxel 的那些像素之甜甜圈遮罩號多數;沒有點落入 = 該視角沒看到。
原說明: 「每個共同可見視角都在同一張遮罩才相連」的切碎規則:純度與碎的程度,和現行語意分群並排。

★ 新檔(2026-11-28,使用者同意規格)。唯讀;寫本目錄 RESULT_allview_mask_rule[_n<N>].md。
voxel 集合:現行 v4 上游語意群 srp_hull_semclusterMKks_r640f16_am1_{g} 有群號的表面 voxel(兩種分法用同一批 voxel 比)。
遮罩:mobilesamv2_fast 的 kept_object_masks → 去手臂/夾爪遮罩(≥0.5 落在 srp_arm_masks)→ donut_masks(nest_thr 0.8);同語意分群。
  **不用原始遮罩**(使用者:原始遮罩同時有同物體與不同物體兩種情況,分不開)。
每像素遮罩號 = 第一張包含它的遮罩(同投票程式的 break);手臂像素不算。
voxel 在某視角的遮罩 = 它在 z-buffer(完整實心 occupancy 遮擋,CG.zbuffer_visible)最前的像素中最多的遮罩號。
規則:26 相鄰的兩 voxel,只要某個兩者都有遮罩號的視角遮罩號不同 → 切開;某一方沒有遮罩號(看不到或落在遮罩外)的視角不算數。
  不切的相鄰對做連通 → 新的群。
真值:srp_hull_meshowner_am1(GT 網格;0 鬼影、1..N 物體、N+1 接觸面)。
用法:diag_allview_mask_rule.py [N 場,等距抽樣;預設 100]
"""
import json, re, sys
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path
import numpy as np, cv2
from scipy import sparse
from scipy.sparse.csgraph import connected_components
H = Path(__file__).resolve().parent; R = H.parents[1]; EV = R / "data" / "eval"
sys.path[:0] = [str(R / "srp" / "io"), str(R / "srp" / "stage2_instances")]
import camera as cam, masks as MK, viewpoints as VP   # noqa: E402
import cg_associate as CG                              # noqa: E402
from voxel_sem_cluster_donut import donut_masks        # noqa: E402
CAP = R / "data" / "captures_fast"; SAM = EV / "mobilesamv2_fast"; ARM = EV / "srp_arm_masks"; HULL = EV / "srp_hull_mv2_v12_am1"
WANT = set(VP.selected_view_names(12)); NLIM = int(sys.argv[1]) if len(sys.argv) > 1 else 100
OFFS = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]


def view_masks(sc, vd, g):
    km = MK.kept_object_masks(vd); ms = [m for m, _ in km]
    ap = ARM / sc / f"{vd.name}_arm.png"; arm = (cv2.imread(str(ap), 0) > 127) if ap.is_file() else None
    if arm is not None and ms:
        ms = [m for m in ms if (m & arm).sum() / max(int(m.sum()), 1) < 0.5]
    if not ms: return None, arm
    ms = donut_masks(ms, thr=0.8)
    mid = np.full(ms[0].shape, -1, np.int32)
    for i, m in enumerate(ms):
        mid[(mid < 0) & m] = i
    if arm is not None: mid[arm] = -1
    return mid, arm


def scene(sc):
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    hz = np.load(HULL / sc / "hull.npz"); occ = hz["occupancy"].astype(bool); gm = hz["grid_min"]; vs = float(hz["voxel_size"])
    shell = np.load(EV / "srp_hull_mvssurf_r640f16_am1" / sc / "instances.npz")["labels"] == 1
    vox = np.array(np.nonzero(shell)).T; M = len(vox)
    grid = np.full(occ.shape, -1, np.int64); grid[tuple(vox.T)] = np.arange(M)
    VM = []; MO = []
    _oz = np.load(EV / "srp_hull_meshowner_am1" / sc / "owner.npz"); NOBJ = len(json.loads(str(_oz["build_meta"]))["labelmap"]); OWN = _oz["owner"][tuple(vox.T)]
    mdir = EV / "mvsanywhere" / sc / "r640_dr"; meta = json.loads((mdir / "meta.json").read_text()); H0, W0 = meta["input_hw"]
    sdir = CAP / f"multi_{sc.split('_')[0]}" / sc
    for vname in meta["views"]:
        if vname not in WANT: continue
        vd = SAM / sc / vname
        mid, _ = view_masks(sc, vd, g)
        vm = np.full(M, -1, np.int64)
        if mid is not None:
            d = np.load(mdir / f"depth_{vname}.npz")["depth"].astype(np.float32); Hd, Wd = d.shape
            midd = cv2.resize(mid.astype(np.int32), (Wd, Hd), interpolation=cv2.INTER_NEAREST) if (Hd, Wd) != mid.shape else mid
            ok = (midd >= 0) & np.isfinite(d) & (d > 0)
            C, Rb = cam.load_pose(sdir / f"{vname}_pose.json"); Rw, t = cam.pose_to_w2c(C, Rb)
            K = cam.intrinsics(W0, H0); K[0] *= Wd / W0; K[1] *= Hd / H0
            yy, xx = np.nonzero(ok); z = d[yy, xx]
            Xc = np.stack([(xx + 0.5 - K[0, 2]) / K[0, 0] * z, (yy + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1); Pw = (Xc - t) @ Rw
            ix = np.floor((Pw - gm) / vs).astype(int); inb = np.all((ix >= 0) & (ix < np.array(occ.shape)), 1)
            pv = np.full(len(ix), -1, np.int64); pv[inb] = grid[tuple(ix[inb].T)]; mf = midd[yy, xx]
            s_ = pv >= 0
            if s_.any():
                key = pv[s_] * 4096 + mf[s_]; u, c = np.unique(key, return_counts=True)
                vv = u // 4096; mm = u % 4096; o = np.lexsort((-c, vv)); vv, mm = vv[o], mm[o]
                first = np.r_[True, vv[1:] != vv[:-1]]; vm[vv[first]] = mm[first]
                oo = OWN[pv[s_]]; okr = (oo >= 1) & (oo <= NOBJ); mo = {}
                for mval in np.unique(mf[s_]):
                    t_ = oo[okr & (mf[s_] == mval)]
                    mo[int(mval)] = int(np.bincount(t_).argmax()) if t_.size else 0
                MO.append(mo)
            else: MO.append({})
        else: MO.append({})
        VM.append(vm)
    if len(VM) != 12: raise AssertionError(f"{sc}: 視角 {len(VM)} != 12")
    VM = np.stack(VM, 1)
    A, B = [], []
    for d in OFFS:
        nb = vox + np.array(d); ok = np.all((nb >= 0) & (nb < np.array(occ.shape)), 1)
        j = np.full(M, -1, np.int64); j[ok] = grid[tuple(nb[ok].T)]; s = j >= 0
        A.append(np.nonzero(s)[0]); B.append(j[s])
    A = np.concatenate(A); B = np.concatenate(B)
    va_, vb_ = VM[A], VM[B]; comp = (va_ >= 0) & (vb_ >= 0); diff = (comp & (va_ != vb_)).any(1); nc_ = comp.sum(1)
    out = {}
    for k in (1, 2):
        keep = (nc_ >= k) & ~diff
        gph = sparse.coo_matrix((np.ones(keep.sum()), (A[keep], B[keep])), shape=(M, M))
        _, lab_ = connected_components(gph, directed=False); out[k] = (lab_, int((~keep).sum()))
    return g, vox, out, VM, MO, A, B, comp, diff, nc_, OWN, NOBJ



from collections import Counter
S = (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split(); S = S[::max(1, len(S) // NLIM)][:NLIM]
C = Counter()
for sc in S:
    if not sc.startswith("stkb"): continue
    g, vox, out, VM, MO, A, B, comp, diff, nc_, ow, N = scene(sc)
    lab = out[2][0]; keep = (nc_ >= 2) & ~diff
    real = (ow >= 1) & (ow <= N)
    for name, sel in (("跨物體(沒切開)", keep & real[A] & real[B] & (ow[A] != ow[B]) & (lab[A] == lab[B])),
                      ("同物體(對照)", keep & real[A] & real[B] & (ow[A] == ow[B]))):
        for i in np.nonzero(sel)[0]:
            a, b = A[i], B[i]
            for v in np.nonzero(comp[i])[0]:
                m = VM[a, v]; o = MO[v].get(int(m), 0); C[name, "可比較視角"] += 1
                if name.startswith("同"):
                    C[name, "遮罩屬於自己物體" if o == ow[a] else ("遮罩屬於別的物體" if o > 0 else "遮罩物體不明")] += 1
                else:
                    if o == ow[a] or o == ow[b]: C[name, "遮罩屬於其中一邊(另一邊拿到隔壁的遮罩)"] += 1
                    elif o > 0: C[name, "遮罩屬於第三個物體"] += 1
                    else: C[name, "遮罩物體不明(點都落在鬼影)"] += 1
            C[name, "相鄰對"] += 1
L = ["# 嚴格 B2 仍相連的跨物體相鄰對:拿到的遮罩屬於哪個物體(stkb)\n", f"- 產生:`srp/stage4_probe/diag_mvs_mask_bleed.py {NLIM}`;{NLIM} 場中 stkb 場;遮罩的物體 = 該視角落進此遮罩之 MVS 點所在修正殼 voxel 的 GT 歸屬多數。\n", "| 類別 | 項目 | 數量 |", "|---|---|---|"]
for k, v in sorted(C.items()): L.append(f"| {k[0]} | {k[1]} | {v} |")
(H / f"RESULT_mvs_mask_bleed_n{NLIM}.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
