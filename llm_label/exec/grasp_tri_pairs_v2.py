#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_tri_pairs_v2.py — ＝grasp_tri_pairs.py，唯一差別：擦邊處理（使用者 2026-11-23「好」）。★ 新檔；grasp_tri_pairs.py 不改。
理由（058_golf_ball q01，凸塊 vs 三角形 1766）：全程不相交（fcl 三種判法皆 0），最近距離 ≈0.105 mm≈TOL；
  往內推停在距離 ≤ TOL 處，往外推一步跨過最近點 → 兩頭不一致 raise（grasp_convex_pairs_v3 說明已註「擦邊時誤差可能 > TOL」）。
改：往內找到 hi、往外推不到接觸時，在 hi 檢查 fcl 實心相交：
  不相交＝擦邊 → 記單點區間 [hi, hi]、n_graze＋1；相交仍兩頭不一致 → raise（同原）。
"""
import time

import fcl
import numpy as np

import grasp_convex_pairs_v3 as CP
import grasp_tri_pairs as T1

TOL, PAD = T1.TOL, T1.PAD
slab_ranges, merge, winding, TriMesh = T1.slab_ranges, T1.merge, T1.winding, T1.TriMesh


def pair_interval(P, ob, a_lo, a_hi, w, d0, d_far):
    """回 ((lo, hi) 或 None, 步數, 是否擦邊)。"""
    st = 0
    ds = min(d_far, a_hi + PAD)
    if CP._dist(P, ob, 0.0, ds, w) <= TOL:
        hi = np.inf
    else:
        hi, k = CP._advance(P, ob, 0.0, ds, w, -1, a_lo - PAD); st += k
        if hi is None:
            return None, st, False
    lo, k = CP._advance(P, ob, 0.0, a_lo - PAD, w, +1, a_hi + PAD); st += k
    if lo is None:
        if not np.isfinite(hi):
            raise RuntimeError("d_far 處仍接觸但往外推不到接觸")
        P.o.setTransform(fcl.Transform(np.eye(3), hi * np.asarray(w, float)))
        if fcl.collide(P.o, ob[0], fcl.CollisionRequest(), fcl.CollisionResult()) > 0:
            raise RuntimeError(f"往內有接觸且實心相交（hi={hi}）但往外推不到接觸")
        return (hi, hi), st, True
    return (lo, hi), st, False


def blocked(P, M, w, d0, d_far):
    """同 grasp_tri_pairs.blocked，多回 n_graze。"""
    t0 = time.perf_counter(); w = np.asarray(w, float)
    a, b = slab_ranges(P, M.lo, M.hi, w)
    cand = np.nonzero((a <= b) & (b >= d0) & (a <= d_far))[0]
    I, st, ng = [], 0, 0
    for i in cand:
        r, k, g = pair_interval(P, M.ob(int(i)), float(a[i]), float(b[i]), w, d0, d_far); st += k; ng += g
        if r is not None:
            I.append(r)
    C = merge(I)
    edges = [d0] + [x for iv in C for x in iv] + [d_far]
    gaps = [(edges[j], edges[j + 1]) for j in range(0, len(edges), 2) if edges[j + 1] > edges[j]]
    gw = winding(M.V, M.F, np.array([P.V[0] + 0.5 * (g0 + g1) * w for g0, g1 in gaps])) if gaps else np.zeros(0)
    Bk = merge(C + [g for g, x in zip(gaps, gw) if x > 0.5])
    return dict(blocked=Bk, n_cand=int(len(cand)), n_contact=len(I), n_graze=ng, n_gap=len(gaps), gap_w=gw.tolist(), steps=st,
                t=time.perf_counter() - t0)
