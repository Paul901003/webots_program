#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_allview_mask_rule_mvs_why.py — (函式複製自 diag_allview_mask_rule_mvs.py,原檔不改)MVS 一致版切完仍混兩物體的群:為什麼沒被切開。
 (複製自 diag_allview_mask_rule.py,原檔不改)**一致標準版**:voxel 在各視角的遮罩改由 MVS 決定(不用 z-buffer)。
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
    vox = np.array(np.nonzero(base > 0)).T; M = len(vox)
    grid = np.full(occ.shape, -1, np.int64); grid[tuple(vox.T)] = np.arange(M)
    VM = []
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
        VM.append(vm)
    if len(VM) != 12: raise AssertionError(f"{sc}: 視角 {len(VM)} != 12")
    VM = np.stack(VM, 1)
    A, B = [], []
    for d in OFFS:
        nb = vox + np.array(d); ok = np.all((nb >= 0) & (nb < np.array(occ.shape)), 1)
        j = np.full(M, -1, np.int64); j[ok] = grid[tuple(nb[ok].T)]; s = j >= 0
        A.append(np.nonzero(s)[0]); B.append(j[s])
    A = np.concatenate(A); B = np.concatenate(B)
    va_, vb_ = VM[A], VM[B]; cut = ((va_ >= 0) & (vb_ >= 0) & (va_ != vb_)).any(1)
    keep = ~cut
    gph = sparse.coo_matrix((np.ones(keep.sum()), (A[keep], B[keep])), shape=(M, M))
    _, newlab = connected_components(gph, directed=False)
    return g, vox, newlab, VM, A, B, keep



S = (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split(); S = S[::max(1, len(S) // NLIM)][:NLIM]
C = Counter(); rows = []
for sc in S:
    g, vox, lab, VM, A, B, keep = scene(sc)
    if g != "stkb": continue
    oz = np.load(EV / "srp_hull_meshowner_am1" / sc / "owner.npz"); N = len(json.loads(str(oz["build_meta"]))["labelmap"]); ow = oz["owner"][tuple(vox.T)]
    real = (ow >= 1) & (ow <= N)
    for k in np.unique(lab):
        sel = lab == k; o = ow[sel & real]
        if np.unique(o).size < 2: continue
        C["混合群"] += 1
        # 群內「保留(沒切)」的相鄰對,兩端都是真實且屬不同物體 = 直接跨物體連接
        kk = keep & sel[A] & sel[B] & real[A] & real[B] & (ow[A] != ow[B])
        a, b = A[kk], B[kk]; va, vb = VM[a], VM[b]
        both = (va >= 0) & (vb >= 0); same = both & (va == vb)
        nboth = both.sum(1)
        t_same = int((nboth > 0).sum())          # 有可比較視角,且全部同遮罩(沒切 = 沒有不同)
        t_never = int((nboth == 0).sum())        # 沒有任何可比較視角
        # 沒有可比較視角的原因:一方 12 視角都看不到 / 看得到但都在遮罩外
        vis_a = (VM[a] != -1); never_vis = int(((~vis_a.any(1)) | (~(VM[b] != -1).any(1)))[nboth == 0].sum())
        C["直接跨物體相鄰對_可比較視角數合計"] += int(nboth.sum()); C["直接跨物體相鄰對_兩端各自有遮罩的視角數合計"] += int(((va >= 0).sum(1) + (vb >= 0).sum(1)).sum())
        C["直接跨物體相鄰對"] += len(a); C["其中:可比較視角都同一遮罩"] += t_same; C["其中:沒有可比較視角"] += t_never
        cls = "有直接跨物體連接" if len(a) else "只經鬼影/接觸面相連(沒有直接跨物體相鄰對)"
        C["群:" + cls] += 1
        if len(a): C["群:直接連接以同遮罩為主" if t_same >= t_never else "群:直接連接以沒有可比較視角為主"] += 1
        rows.append(dict(scene=sc, grp=int(k), n=int(sel.sum()), minor=int(o.size - np.bincount(o).max()), direct=len(a), same=t_same, never=t_never))
L = ["# 每視角同遮罩規則(MVS 一致版)下仍混兩物體的群:原因(stkb)\n", f"- 產生:`srp/stage4_probe/diag_allview_mask_rule_mvs_why.py {NLIM}`,{datetime.now().isoformat(timespec='seconds')};{len(S)} 場中的 stkb 場;真值 srp_hull_meshowner_am1。",
     "- 直接跨物體相鄰對 = 群內 26 相鄰、沒被切開、兩端都是真實 voxel 且屬不同物體。可比較視角 = 兩端都有遮罩號的視角。",
     "- 規則下「沒被切開」只有兩種:可比較視角裡全都同一張遮罩,或根本沒有可比較視角。\n", "| 項目 | 數量 |", "|---|---|"]
for k_, v in C.items(): L.append(f"| {k_} | {v} |")
L += ["\n## 逐群\n", "| 場 | 群 | voxel | 次要真實voxel | 直接跨物體相鄰對 | 同遮罩 | 沒有可比較視角 |", "|---|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda r: -r["minor"]): L.append(f"| {r['scene']} | {r['grp']} | {r['n']} | {r['minor']} | {r['direct']} | {r['same']} | {r['never']} |")
(H / f"RESULT_allview_mask_rule_mvs_why_n{NLIM}.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
