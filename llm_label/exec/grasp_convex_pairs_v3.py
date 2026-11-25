#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_convex_pairs_v3.py — ＝grasp_convex_pairs_v2.py，唯一差別：距離＝「實心凸體相交 → −1；否則三角網格表面最短距離（分開時＝精確）」。
修正理由（2026-11-22，使用者「好」）：v2 的 fcl.Convex 距離（GJK）會高估（stkb3_scene0109 凸塊 62 vs O1 方塊：GJK 1.162 mm、網格精確 1.000 mm），
保守推進因而越過接觸點、碰撞結束處估深 ≈0.1 mm → 重驗沒過。相交判定仍用實心（v2 修的「方塊整顆在凸塊內」）。
v2 說明：＝grasp_convex_pairs.py，唯一差別：凸塊用 fcl.Convex（實心 GJK）取代 BVHModel（三角面殼）。
修正理由（2026-11-22，使用者「好」）：BVHModel 只算三角面，5 mm 方塊整顆落在凸塊內部不碰面時 fcl 判不碰（10 cm 方塊網格內 5 mm 方塊：BVH 距離 0.0475、collide 0；Convex 距離 −1、collide 1）。
原說明：凸塊配對法：一組凸塊沿 w 平移，對一組凸障礙物（軸向方塊＋可選間距 r），求「從 d0 往外第一個全部不碰的 d」。
★ 新檔（SPEC_grasp_convex_c2.md，使用者 2026-11-22「好」）。
依據：凸 A 沿 w 平移、與凸 B 重疊的 d 集合＝{d: d·w ∈ B ⊕ (−A)}，Minkowski 和仍凸 → 直線交凸集＝單一一段 [lo, hi]（數學推導）。
每對：
  外框重疊範圍 [a_lo, a_hi]（兩個軸向外框沿 w 的區間交集，直接算；方塊外擴 r）；與 [d0, d_far] 無交集 → 不算（只會多留）。
  hi：自 min(d_far, a_hi＋1 mm) 往內保守推進（每步走 距離−TOL/2，距離 ≤ TOL 停）；起點就 ≤ TOL → hi＝+inf（到 d_far 都重疊）。
  lo：自 a_lo−1 mm（外框已分開）往外保守推進；推過 a_hi 仍未接觸 → 這對不重疊。
  距離＝fcl.distance(凸塊網格 BVH, fcl.Box) − r。停在距離 ≤ TOL 處 → 每段只會算大（偏保守）；沿 w 的誤差在擦邊時可能 > TOL（同 grasp_hull_ca）。
結果＝prep_d_round.min_clear(所有段, d0)；> d_far → None。
"""
import time

import fcl
import numpy as np

import grasp_hull_ca as CA
import prep_d_round as PD

TOL = CA.TOL
MAXIT = CA.MAXIT
PAD = 1e-3


class Piece:
    def __init__(self, V, F):
        self.V = np.asarray(V, float); self.lo, self.hi = self.V.min(0), self.V.max(0)
        F = np.asarray(F, np.int64)
        self.o = fcl.CollisionObject(fcl.Convex(self.V, len(F), np.c_[np.full(len(F), 3), F].ravel().astype(np.int32)), fcl.Transform())
        self.m = fcl.CollisionObject(CA.bvh(self.V, F), fcl.Transform())      # 表面網格：分開時距離精確


def _box_obj(lo, hi):
    """回 (實心 fcl.Box, 表面網格 BVH)。"""
    import trimesh
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    bm = trimesh.creation.box(extents=hi - lo); bm.apply_translation((lo + hi) / 2)
    return (fcl.CollisionObject(fcl.Box(*(hi - lo)), fcl.Transform(np.eye(3), (lo + hi) / 2)),
            fcl.CollisionObject(CA.bvh(np.asarray(bm.vertices, float), np.asarray(bm.faces, int)), fcl.Transform()))


def _aabb_range(P, blo, bhi, w):
    a, b = -np.inf, np.inf
    for k in range(3):
        if abs(w[k]) < 1e-15:
            if P.hi[k] < blo[k] or P.lo[k] > bhi[k]:
                return np.inf, -np.inf
            continue
        t1, t2 = (blo[k] - P.hi[k]) / w[k], (bhi[k] - P.lo[k]) / w[k]
        a, b = max(a, min(t1, t2)), min(b, max(t1, t2))
    return a, b


def _dist(P, ob, r, d, w):
    solid, mesh = ob
    T = fcl.Transform(np.eye(3), d * w); P.o.setTransform(T); P.m.setTransform(T)
    if fcl.collide(P.o, solid, fcl.CollisionRequest(), fcl.CollisionResult()) > 0:
        return -1.0
    return fcl.distance(P.m, mesh, fcl.DistanceRequest(), fcl.DistanceResult()) - r


def _advance(P, ob, r, d, w, sgn, d_stop):
    """自 d 沿 sgn（−1 往內、+1 往外）推進到距離 ≤ TOL；回 (d 或 None〔越過 d_stop〕, 步數)。"""
    it = 0
    while True:
        x = _dist(P, ob, r, d, w)
        if x <= TOL:
            return d, it
        it += 1
        if it > MAXIT:
            raise RuntimeError(f"凸塊推進超過 {MAXIT} 步（d={d}）")
        d += sgn * (x - TOL / 2)
        if (sgn < 0 and d < d_stop) or (sgn > 0 and d > d_stop):
            return None, it


def first_clear(pieces, boxes, w, d0, d_far):
    """pieces：[Piece]（d＝0 世界座標）；boxes：[(lo, hi, r, label)]；回 dict(d, by, n_pairs, steps_hi, steps_lo, t)。"""
    t0 = time.perf_counter(); w = np.asarray(w, float)
    I, who, n, sh, sl = [], [], 0, 0, 0
    obs = [(_box_obj(lo, hi), np.asarray(lo, float) - r, np.asarray(hi, float) + r, r, lab) for lo, hi, r, lab in boxes]
    for i, P in enumerate(pieces):
        for ob, blo, bhi, r, lab in obs:
            a_lo, a_hi = _aabb_range(P, blo, bhi, w)
            if a_lo > a_hi or a_hi < d0 or a_lo > d_far:
                continue
            n += 1
            ds = min(d_far, a_hi + PAD)
            if _dist(P, ob, r, ds, w) <= TOL:
                hi = np.inf
            else:
                hi, k = _advance(P, ob, r, ds, w, -1, a_lo - PAD); sh += k
                if hi is None:
                    continue                      # 外框範圍內都沒接觸
            lo, k = _advance(P, ob, r, a_lo - PAD, w, +1, a_hi + PAD); sl += k
            if lo is None:
                raise RuntimeError(f"凸塊 {i}↔{lab}：往內有接觸（hi={hi}）但往外推不到接觸")
            I.append((lo, hi)); who.append((i, lab))
    I = np.array(I) if I else np.zeros((0, 2))
    d, idx = PD.min_clear(I, d0) if len(I) else (float(d0), None)
    if d is None or d > d_far:
        return dict(d=None, by=None if idx is None else who[idx][1], n_pairs=n, steps_hi=sh, steps_lo=sl, t=time.perf_counter() - t0)
    return dict(d=float(d), by=None if idx is None else who[idx][1], n_pairs=n, steps_hi=sh, steps_lo=sl, n_int=len(I), t=time.perf_counter() - t0)
