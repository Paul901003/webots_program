#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_hull_ca.py — 剛體沿 w 平移，對 hull 網格（fcl BVH）＋桌子做保守推進（conservative advancement）。★ 新檔
（使用者 2026-11-22「讓 fcl 直接拿 hull 網格建 BVH 來算距離…保守推進…照這個試試看」「三場」）。
障礙物（Obstacles）：每個 hull＝(標籤, 體素形狀 grasp_hull_sweep.Shape, 平移量 off)：fcl 用 Shape 外表面網格＋off；「剛體頂點在內」用 Shape.occ 查（點−off）。
  桌子＝軸向方塊 (lo, hi) 與間距 r（距離 − r）。
first_contact(body, w, obs, d_start, d_low)（另回 d_prev＝停下前一個推進點）：從 d_start 往內（d 減少）。每步 δ＝min(到各 hull 的 fcl 距離, 桌子距離 − r)；
  剛體任一頂點落在某 hull 佔據體素內 → δ＝0。δ ≤ TOL → 停（接觸）；否則 d −= δ − TOL/2（距離 1-Lipschitz：平移 δ 不會穿過任何東西；少走 TOL/2 使停下處距離 ≥ TOL/2）。d < d_low → 無接觸。
free_at(body, w, obs, d)：d 處不碰（fcl.collide 無接觸、無頂點在內、桌子距離 > r）。
first_free(parts, d0, d_far)：parts＝[(標籤, body, obs)]，求 ≥ d0 且所有 part 都不碰的 d（保守）：
  d＝d0；有 part 在 d 碰 → 該 part 自 d_far 往內 first_contact 的接觸處 b（(b, d_far] 必不碰）→ d＝max(d, b)；重複到全部不碰。
  d_far 處就碰 → None。若 d0～b 之間另有不碰的空隙會漏掉（d 偏淺、不會撞）。
限制：TOL＝1e-4 m；停在歐氏距離 ≤ TOL，沿 w 可多於 TOL（verify_hull_ca.py：中位 0.048、最大 1.049 mm）；形狀整個在剛體內且剛體頂點不在形狀內者不計（同 prep_d_round.intervals）。
"""
import time

import fcl
import numpy as np

TOL = 1e-4
MAXIT = 5000
_REQ = fcl.CollisionRequest


def bvh(V, F):
    m = fcl.BVHModel(); m.beginModel(len(V), len(F)); m.addSubModel(np.asarray(V, float), np.asarray(F, np.int32)); m.endModel()
    return m


class Obstacles:
    def __init__(self, shapes, table=None, offsets=None, labels=None):
        offsets = offsets or [np.zeros(3)] * len(shapes)
        labels = labels or [S.label for S in shapes]
        self.items = [(l, S, np.asarray(o, float), fcl.CollisionObject(bvh(S.V + np.asarray(o, float), S.F), fcl.Transform()))
                      for l, S, o in zip(labels, shapes, offsets)]
        self.table = None
        if table is not None:
            lo, hi, r = table
            self.table = (fcl.CollisionObject(fcl.Box(*(np.asarray(hi) - np.asarray(lo))), fcl.Transform(np.eye(3), (np.asarray(lo) + np.asarray(hi)) / 2)), float(r))

    def __add__(self, other):
        o = Obstacles([]); o.items = self.items + other.items
        if self.table is not None and other.table is not None and self.table is not other.table:
            raise ValueError("兩組都有桌子")
        o.table = self.table if self.table is not None else other.table
        return o


def _inside(V, S, off):
    ijk = np.floor((V - off - S.gm) / S.vs).astype(np.int64)
    ok = ((ijk >= 0) & (ijk < np.array(S.occ.shape))).all(1)
    return bool(ok.any() and S.occ[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]].any())


class _Moving:
    def __init__(self, body):
        self.o = fcl.CollisionObject(bvh(body.V, body.F), fcl.Transform())
        self.V = body.V[np.unique(body.F)]

    def at(self, d, w):
        self.o.setTransform(fcl.Transform(np.eye(3), d * w))
        return self.V + d * w


def _margin(M, Vd, obs):
    best, by = np.inf, None
    for lab, S, off, o in obs.items:
        if _inside(Vd, S, off):
            return 0.0, lab
        x = fcl.distance(M.o, o, fcl.DistanceRequest(), fcl.DistanceResult())
        if x < best:
            best, by = x, lab
    if obs.table is not None:
        o, r = obs.table
        x = fcl.distance(M.o, o, fcl.DistanceRequest(), fcl.DistanceResult()) - r
        if x < best:
            best, by = x, "table"
    return best, by


def first_contact(body, w, obs, d_start, d_low, M=None):
    """回 dict(d, by, it, t)；d＝None＝到 d_low 都沒碰。在 d_start 就碰 → it＝0、d＝d_start。"""
    t0 = time.perf_counter(); w = np.asarray(w, float); M = M or _Moving(body)
    d, it, prev = float(d_start), 0, None
    while True:
        best, by = _margin(M, M.at(d, w), obs)
        if best <= TOL:
            return dict(d=d, by=by, it=it, t=time.perf_counter() - t0, d_prev=prev)
        it += 1
        if it > MAXIT:
            raise RuntimeError(f"保守推進超過 {MAXIT} 步（d={d}）")
        prev = d; d -= best - TOL / 2          # 少走 TOL/2：停下處距離必 ≥ TOL/2 > 0（不會剛好貼住被判相撞；同 _A_scan 少走 EPS_D）
        if d < d_low:
            return dict(d=None, by=None, it=it, t=time.perf_counter() - t0)


def free_at(body, w, obs, d, M=None):
    """回 (不碰?, 碰到的標籤)。"""
    w = np.asarray(w, float); M = M or _Moving(body); Vd = M.at(d, w)
    for lab, S, off, o in obs.items:
        if _inside(Vd, S, off) or fcl.collide(M.o, o, _REQ(), fcl.CollisionResult()) > 0:
            return False, lab
    if obs.table is not None:
        o, r = obs.table
        if fcl.distance(M.o, o, fcl.DistanceRequest(), fcl.DistanceResult()) - r <= 0:
            return False, "table"
    return True, None


def first_free(parts, w, d0, d_far):
    """回 dict(d, by, it, t)；d＝None＝d_far 處仍碰（by＝碰到者）。by＝最後一次把 d 往外推的「part↔障礙物」，沒推＝None。"""
    t0 = time.perf_counter(); w = np.asarray(w, float)
    Ms = [(pl, _Moving(b), obs) for pl, b, obs in parts]
    d, by, it, bound = float(d0), None, 0, {}
    while True:
        bad = None
        for pl, M, obs in Ms:
            ok, lab = free_at(None, w, obs, d, M)
            if not ok:
                bad = (pl, M, obs, lab); break
        if bad is None:
            return dict(d=d, by=by, it=it, t=time.perf_counter() - t0)
        pl, M, obs, lab = bad
        if pl in bound:                    # 已算過此 part 的外側邊界、仍碰 → 不該發生（(b, d_far] 必不碰）
            raise RuntimeError(f"first_free：{pl} 在 d={d} 仍碰 {lab}（外側邊界 {bound[pl]}）")
        r = first_contact(None, w, obs, d_far, d, M)
        it += 1
        if r["d"] is not None and r["it"] == 0:
            return dict(d=None, by=f"{pl}↔{r['by']}", it=it, t=time.perf_counter() - t0)
        bound[pl] = r["d"]
        if r["d"] is None or r["d"] <= d:  # d 到 d_far 之間沒接觸卻在 d 碰：只可能是 d 本身剛好接觸 → 推出 TOL
            raise RuntimeError(f"first_free：{pl} 在 d={d} 碰 {lab}，但自 {d_far} 往內到 {d} 無接觸")
        nd = r["d"]
        if not free_at(None, w, obs, nd, M)[0]:      # 停在歐氏距離 ≤ TOL 處仍可能剛好接觸 → 用上一個推進點（距離 > TOL，必不碰）
            nd = r["d_prev"]
        d, by = nd, f"{pl}↔{r['by']}"
