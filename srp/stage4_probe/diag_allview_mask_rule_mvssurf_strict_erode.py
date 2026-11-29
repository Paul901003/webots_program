#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_allview_mask_rule_mvssurf_strict_erode.py — (複製自 diag_allview_mask_rule_mvssurf_strict.py,原檔不改)
  加 env MASK_ERODE(遮罩邊界 ≤ N 像素不用,深度解析度)與 A_ROOT(做法 A 的 root 前綴);另列真實 voxel 平均有遮罩號視角數。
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
import os
MASK_ERODE = float(os.environ.get("MASK_ERODE", "0")); A_ROOT = os.environ.get("A_ROOT", "srp_hull_semclusterMVSS_r640f16_am1")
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
            if MASK_ERODE > 0:
                _e = np.zeros(midd.shape, bool); _d = midd[:, 1:] != midd[:, :-1]; _e[:, 1:] |= _d; _e[:, :-1] |= _d; _d = midd[1:] != midd[:-1]; _e[1:] |= _d; _e[:-1] |= _d
                midd = np.where(cv2.distanceTransform((~_e).astype(np.uint8), cv2.DIST_L2, 3) <= MASK_ERODE, -1, midd)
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
    va_, vb_ = VM[A], VM[B]; comp = (va_ >= 0) & (vb_ >= 0); diff = (comp & (va_ != vb_)).any(1); nc_ = comp.sum(1)
    out = {}
    for k in (1, 2):
        keep = (nc_ >= k) & ~diff
        gph = sparse.coo_matrix((np.ones(keep.sum()), (A[keep], B[keep])), shape=(M, M))
        _, lab_ = connected_components(gph, directed=False); out[k] = (lab_, int((~keep).sum()))
    return g, vox, base, out, len(A), VM


def stats(lab, ow, N):
    out = Counter(); sizes = []; per_obj = defaultdict(int)
    for k in np.unique(lab):
        o = ow[lab == k]; real = o[(o >= 1) & (o <= N)]; sizes.append(int(o.size))
        if real.size == 0: out["全鬼影/只有接觸面"] += 1; continue
        mn = int(np.bincount(real).argmax()); per_obj[mn] += 1
        if np.unique(real).size >= 2: out["≥2物體真實"] += 1; out["次要真實voxel"] += int((real != mn).sum())
        elif (o == 0).any(): out["單一物體+鬼影"] += 1
        else: out["純單一物體"] += 1
    s = np.array(sizes); out["群數"] = len(s); out["1voxel群"] = int((s == 1).sum()); out["2-10群"] = int(((s >= 2) & (s <= 10)).sum())
    out["11-50群"] = int(((s >= 11) & (s <= 50)).sum()); out[">50群"] = int((s > 50).sum())
    out["真實voxel"] = int(((ow >= 1) & (ow <= N)).sum()); out["物體"] = N; out["每物體群數合計"] = sum(per_obj.values()); out["沒有群的物體"] = N - len(per_obj)
    return out


S = (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split(); S = S[::max(1, len(S) // NLIM)][:NLIM]
AG = defaultdict(Counter); CUT = Counter()
for sc in S:
    g, vox, base, out_, npair, VM = scene(sc)
    oz = np.load(EV / "srp_hull_meshowner_am1" / sc / "owner.npz"); N = len(json.loads(str(oz["build_meta"]))["labelmap"]); owg = oz["owner"]; ow = owg[tuple(vox.T)]
    if (ow < 0).any(): raise AssertionError(f"{sc}: voxel 不在 occupancy")
    bv = np.array(np.nonzero(base > 0)).T
    A_ = np.load(EV / f"{A_ROOT}_{g}" / sc / "instances.npz")["labels"]; av = np.array(np.nonzero(A_ > 0)).T
    _sh = np.zeros(A_.shape, bool); _sh[tuple(vox.T)] = True
    if ((A_ > 0) & ~_sh).any(): raise AssertionError(f"{sc}: 做法 A 有群號 voxel 不在修正殼內")
    CUT[g + "_A沒群號的修正殼voxel"] += int((_sh & (A_ == 0)).sum()); CUT[g + "_修正殼voxel"] += int(_sh.sum())
    AG[("現行語意分群(原殼)", g)] += stats(base[tuple(bv.T)], owg[tuple(bv.T)], N); AG[("A:修正殼+語意分群", g)] += stats(A_[tuple(av.T)], owg[tuple(av.T)], N)
    for k, (lab_, ncut) in out_.items():
        AG[(f"B{k}:修正殼+嚴格同遮罩(≥{k}可比較視角)", g)] += stats(lab_, ow, N); CUT[f"{g}_B{k}_切開"] += ncut
    AG[("場", g)]["場"] += 1; rr = (ow >= 1) & (ow <= N); CUT[g + "_真實voxel"] += int(rr.sum()); CUT[g + "_有遮罩號視角"] += int((VM[rr] >= 0).sum())
    CUT[g + "_相鄰對"] += npair
cols = ["真實voxel", "群數", "純單一物體", "單一物體+鬼影", "≥2物體真實", "全鬼影/只有接觸面", "次要真實voxel", "1voxel群", "2-10群", "11-50群", ">50群", "物體", "每物體群數合計", "沒有群的物體"]
L = ["# 修正殼上的兩種分群 vs 現行語意分群:純度與碎的程度\n",
     f"- 產生:`srp/stage4_probe/diag_allview_mask_rule_mvssurf_strict_erode.py {NLIM}(MASK_ERODE={MASK_ERODE}, A_ROOT={A_ROOT})`,{datetime.now().isoformat(timespec='seconds')};{len(S)} 場(scenes_mk_4350 等距抽樣);真值 srp_hull_meshowner_am1。",
     "- ⚠ voxel 集合不同:現行 = 原殼上有群號 voxel;A、B = MVS 修正殼全部 voxel(兩者相同、已斷言)。比數量要看分母(群數、真實 voxel)。遮罩 = 挖甜甜圈後(不用原始遮罩);某方無遮罩號的視角不算數。",
     "- 每物體群數 = 以該物體為主物體的群數合計 ÷ 物體數(看切多碎)。\n",
     "| 分法 | 組 | 場 | " + " | ".join(cols) + " | 混入佔真實voxel | 每物體平均群數 | 相鄰對被切開 |", "|---|---|---|" + "---|" * (len(cols) + 3)]
for g in ("stkb", "occb", "nb"):
    for meth in ("現行語意分群(原殼)", "A:修正殼+語意分群", "B1:修正殼+嚴格同遮罩(≥1可比較視角)", "B2:修正殼+嚴格同遮罩(≥2可比較視角)"):
        a = AG[(meth, g)]
        kk = meth[:2]; cr = f"{CUT[g+'_'+kk+'_切開']}/{CUT[g+'_相鄰對']}({CUT[g+'_'+kk+'_切開']/max(CUT[g+'_相鄰對'],1):.1%})" if meth.startswith("B") else "—"
        L.append(f"| {meth} | {g} | {AG[('場', g)]['場']} | " + " | ".join(str(a[c]) for c in cols) + f" | {a['次要真實voxel']/max(a['真實voxel'],1):.1%} | {a['每物體群數合計']/max(a['物體'],1):.1f} | {cr} |")
L.append("\n| 組 | 真實voxel平均有遮罩號視角(B 用的那份) | A 沒群號的修正殼 voxel |\n|---|---|---|"); [L.append(f"| {g} | {CUT[g+'_有遮罩號視角']/max(CUT[g+'_真實voxel'],1):.2f} | {CUT[g+'_A沒群號的修正殼voxel']}/{CUT[g+'_修正殼voxel']} |") for g in ("stkb", "occb", "nb")]
out = H / f"RESULT_allview_mask_rule_mvssurf_strict_e{int(MASK_ERODE)}{'' if NLIM == 4350 else '_n' + str(NLIM)}.md"; out.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
