#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_tri_pairs_v3.py — ＝grasp_tri_pairs_v2.py，唯一差別：「無解」標記（hi＝inf）只在真的推到 d_far 時才打（使用者 2026-11-23「是」）。★ 新檔；v2 不改。
v2（與 grasp_convex_pairs_v3）的錯：起點 ds＝min(d_far, 外框重疊上界＋1 mm) 處距離 ≤ TOL 就記 hi＝inf（＝退到 d_far 還碰，無解）。
  但 ds < d_far 時，外框沿 w 已分開 1 mm，斜向 w 在分開的軸上可能只差 ~0.04 mm → 距離可 ≤ TOL 而實際不相交（004_sugar_box q12：ds＝−29.7 mm、距離 0.093 mm、collide 0，
  被判無解，真值在 93.48 mm 後就不碰）。
改：ds < d_far 且距離 ≤ TOL → hi＝ds（有限；外框在 ds 之後沿 w 已分開，不可能相交 → 只多算 ≤ 1 mm，偏保守）；ds＝d_far 且距離 ≤ TOL → hi＝inf（無解，同原）。
其餘（擦邊單點、lo 推進、聯集、空隙 winding）同 v2。
"""
import time

import numpy as np

import grasp_convex_pairs_v3 as CP
import grasp_tri_pairs_v2 as T2

TOL, PAD = T2.TOL, T2.PAD
slab_ranges, merge, winding, TriMesh = T2.slab_ranges, T2.merge, T2.winding, T2.TriMesh


def pair_interval(P, ob, a_lo, a_hi, w, d0, d_far, r=0.0):
    """回 ((lo, hi) 或 None, 步數, 是否擦邊)；r＝間距（物體 0、桌子 R_CLEAR）。"""
    import fcl
    st = 0
    ds = min(d_far, a_hi + PAD)
    if CP._dist(P, ob, r, ds, w) <= TOL:
        hi = np.inf if ds >= d_far else ds
    else:
        hi, k = CP._advance(P, ob, r, ds, w, -1, a_lo - PAD); st += k
        if hi is None:
            return None, st, False
    lo, k = CP._advance(P, ob, r, a_lo - PAD, w, +1, a_hi + PAD); st += k
    if lo is None:
        if not np.isfinite(hi):
            raise RuntimeError("d_far 處仍接觸但往外推不到接觸")
        P.o.setTransform(fcl.Transform(np.eye(3), hi * np.asarray(w, float)))
        if CP._dist(P, ob, r, hi, w) < 0:
            raise RuntimeError(f"往內有接觸且實心相交（hi={hi}）但往外推不到接觸")
        return (hi, hi), st, True
    return (lo, hi), st, False


def blocked(P, M, w, d0, d_far):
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
