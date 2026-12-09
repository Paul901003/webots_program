#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_gt_mesh_ca.py — grasp_hull_ca 的保守推進，障礙物改成 GT 三角網格（G-G 新規則，使用者 2026-11-23「算完對的話直接跑gg」）。★ 新檔；grasp_hull_ca.py 不改。
與 grasp_hull_ca 唯一差別：「剛體在障礙物裡面」的判定。
  hull 版：剛體任一頂點落在佔據體素內。
  本版：剛體每個連通塊取一個代表頂點，winding number（grasp_tri_pairs.winding）> 0.5 → 在裡面。
  依據：剛體不碰網格表面（fcl.collide＝0）時，每個連通塊整塊在網格內或整塊在外 → 一個頂點即可判定；碰表面時 collide 已判接觸。
  代表點不在網格外框內者直接判外（不算 winding）。
first_contact／free_at／first_free 流程與 grasp_hull_ca 一字不差（只換 _inside 呼叫）；障礙物＝MeshShape（V, F, label, bounds）。
"""
import time

import fcl
import numpy as np
import trimesh

import grasp_hull_ca as CA
import grasp_tri_pairs as T1

TOL, MAXIT, _REQ = CA.TOL, CA.MAXIT, CA._REQ


class MeshShape:
    def __init__(self, V, F, label=""):
        self.V, self.F, self.label = np.asarray(V, float), np.asarray(F, np.int64), label
        self.lo, self.hi = self.V.min(0), self.V.max(0)

    @property
    def bounds(self):
        return np.stack([self.lo, self.hi])


class _Moving(CA._Moving):
    def __init__(self, body):
        super().__init__(body)
        F = np.asarray(body.F, np.int64)
        lab = trimesh.graph.connected_component_labels(np.r_[F[:, [0, 1]], F[:, [1, 2]]], node_count=len(body.V))
        used = np.unique(F)
        reps = [int(used[lab[used] == c][0]) for c in np.unique(lab[used])]
        self.R = np.asarray(body.V, float)[reps]

    def reps(self, d, w):
        return self.R + d * w


def _inside(M, d, w, S, off):
    P = M.reps(d, w) - off
    P = P[((P >= S.lo) & (P <= S.hi)).all(1)]
    return bool(len(P) and (T1.winding(S.V, S.F, P) > 0.5).any())


def _margin(M, d, w, obs):
    best, by = np.inf, None
    for lab, S, off, o in obs.items:
        if _inside(M, d, w, S, off):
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
    t0 = time.perf_counter(); w = np.asarray(w, float); M = M or _Moving(body)
    d, it, prev = float(d_start), 0, None
    while True:
        M.at(d, w)
        best, by = _margin(M, d, w, obs)
        if best <= TOL:
            return dict(d=d, by=by, it=it, t=time.perf_counter() - t0, d_prev=prev)
        it += 1
        if it > MAXIT:
            raise RuntimeError(f"保守推進超過 {MAXIT} 步（d={d}）")
        prev = d; d -= best - TOL / 2
        if d < d_low:
            return dict(d=None, by=None, it=it, t=time.perf_counter() - t0)


def free_at(body, w, obs, d, M=None):
    w = np.asarray(w, float); M = M or _Moving(body); M.at(d, w)
    for lab, S, off, o in obs.items:
        if fcl.collide(M.o, o, _REQ(), fcl.CollisionResult()) > 0 or _inside(M, d, w, S, off):
            return False, lab
    if obs.table is not None:
        o, r = obs.table
        if fcl.distance(M.o, o, fcl.DistanceRequest(), fcl.DistanceResult()) - r <= 0:
            return False, "table"
    return True, None


def first_free(parts, w, d0, d_far):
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
        if pl in bound:
            raise RuntimeError(f"first_free：{pl} 在 d={d} 仍碰 {lab}（外側邊界 {bound[pl]}）")
        r = first_contact(None, w, obs, d_far, d, M)
        it += 1
        if r["d"] is not None and r["it"] == 0:
            return dict(d=None, by=f"{pl}↔{r['by']}", it=it, t=time.perf_counter() - t0)
        bound[pl] = r["d"]
        if r["d"] is None or r["d"] <= d:
            raise RuntimeError(f"first_free：{pl} 在 d={d} 碰 {lab}，但自 {d_far} 往內到 {d} 無接觸")
        nd = r["d"]
        if not free_at(None, w, obs, nd, M)[0]:
            nd = r["d_prev"]
        d, by = nd, f"{pl}↔{r['by']}"


def patch():
    """把 grasp_hull_ca 的四個入口換成本版（呼叫端以 CA.<名稱> 取用）。"""
    CA.first_contact, CA.free_at, CA.first_free = first_contact, free_at, first_free
    CA._Moving = _Moving
