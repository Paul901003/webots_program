#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_tri_pairs.py — 凸塊配對法直接用網格三角形（SPEC_grasp_tri_pairs_verify.md，使用者 2026-11-23「好」）。★ 新檔；grasp_convex_pairs_v3 不改（只呼叫其函式）。
一個凸塊 P（grasp_convex_pairs_v3.Piece）沿 w 平移，對網格 M（V, F）：
  1 外框篩選：每個三角形的軸向外框 vs P 外框沿 w 的重疊範圍（slab，numpy 一次算），與 [d0, d_far] 無交集者不算。
  2 每個候選三角形一段 [lo, hi]：同 v3 兩頭保守推進；三角形＝單一三角形 BVH（無內部，殼＝實心；相交用 P 實心 Convex vs 三角形）。
  3 聯集＝P 碰到表面的 d。
  4 聯集之間每段空隙（含頭尾）取中點，P 第 0 頂點算 winding number；> 0.5 → 整段擋住（P 不碰表面時整塊在內或在外）。
回傳：擋住的 d 區間（合併後，升冪）＋記錄。
"""
import time

import fcl
import numpy as np

import grasp_convex_pairs_v3 as CP
import grasp_hull_ca as CA

TOL, PAD = CP.TOL, CP.PAD


def slab_ranges(P, lo, hi, w):
    """每列外框 [lo, hi]（n×3）與 P 外框沿 w 重疊的 d 範圍 (a, b)；a > b ＝不重疊。"""
    a = np.full(len(lo), -np.inf); b = np.full(len(lo), np.inf)
    for k in range(3):
        if abs(w[k]) < 1e-15:
            bad = (P.hi[k] < lo[:, k]) | (P.lo[k] > hi[:, k])
            a[bad], b[bad] = np.inf, -np.inf
            continue
        t1, t2 = (lo[:, k] - P.hi[k]) / w[k], (hi[:, k] - P.lo[k]) / w[k]
        a, b = np.maximum(a, np.minimum(t1, t2)), np.minimum(b, np.maximum(t1, t2))
    return a, b


def pair_interval(P, ob, a_lo, a_hi, w, d0, d_far):
    """同 grasp_convex_pairs_v3.first_clear 單對部分；回 ((lo, hi) 或 None, 步數)。"""
    st = 0
    ds = min(d_far, a_hi + PAD)
    if CP._dist(P, ob, 0.0, ds, w) <= TOL:
        hi = np.inf
    else:
        hi, k = CP._advance(P, ob, 0.0, ds, w, -1, a_lo - PAD); st += k
        if hi is None:
            return None, st
    lo, k = CP._advance(P, ob, 0.0, a_lo - PAD, w, +1, a_hi + PAD); st += k
    if lo is None:
        raise RuntimeError(f"往內有接觸（hi={hi}）但往外推不到接觸")
    return (lo, hi), st


def merge(I):
    out = []
    for lo, hi in sorted(I):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [tuple(x) for x in out]


def winding(V, F, X):
    """X（m×3）每點對網格 (V, F) 的 winding number（立體角和 / 4π；Van Oosterom–Strackee）。"""
    T = V[F]
    out = np.empty(len(X))
    for i, p in enumerate(X):
        A = T - p; a, b, c = A[:, 0], A[:, 1], A[:, 2]
        la, lb, lc = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1), np.linalg.norm(c, axis=1)
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb
        out[i] = 2.0 * np.arctan2(num, den).sum() / (4 * np.pi)
    return out


class TriMesh:
    def __init__(self, V, F):
        self.V, self.F = np.asarray(V, float), np.asarray(F, np.int64)
        T = self.V[self.F]; self.lo, self.hi = T.min(1), T.max(1)
        self._ob = {}

    def ob(self, i):
        if i not in self._ob:
            o = fcl.CollisionObject(CA.bvh(self.V[self.F[i]], np.array([[0, 1, 2]])), fcl.Transform())
            self._ob[i] = (o, o)
        return self._ob[i]


def blocked(P, M, w, d0, d_far):
    """回 dict(blocked=[(lo, hi)], n_cand, n_contact, n_gap, gap_w, steps, t)。"""
    t0 = time.perf_counter(); w = np.asarray(w, float)
    a, b = slab_ranges(P, M.lo, M.hi, w)
    cand = np.nonzero((a <= b) & (b >= d0) & (a <= d_far))[0]
    I, st = [], 0
    for i in cand:
        r, k = pair_interval(P, M.ob(int(i)), float(a[i]), float(b[i]), w, d0, d_far); st += k
        if r is not None:
            I.append(r)
    C = merge(I)
    edges = [d0] + [x for iv in C for x in iv] + [d_far]
    gaps = [(edges[j], edges[j + 1]) for j in range(0, len(edges), 2) if edges[j + 1] > edges[j]]
    gw = winding(M.V, M.F, np.array([P.V[0] + 0.5 * (g0 + g1) * w for g0, g1 in gaps])) if gaps else np.zeros(0)
    Bk = merge(C + [g for g, x in zip(gaps, gw) if x > 0.5])
    return dict(blocked=Bk, n_cand=int(len(cand)), n_contact=len(I), n_gap=len(gaps), gap_w=gw.tolist(), steps=st, t=time.perf_counter() - t0)
