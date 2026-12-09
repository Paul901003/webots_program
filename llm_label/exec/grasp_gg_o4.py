"""grasp_gg_o4.py — ＝grasp_gg_o3.py（cp 複本），只改一處（使用者 2026-11-24：換形狀的目的是留安全距離；「改用一樣形狀我沒意見」；採 (i)）：
  支撐物／目的物在幾何檢查（A 伸入、B 合爪、重驗）的形狀：GT 網格 → 外框方塊（faithful_v4_box.bbox_of），距離仍 5 mm（＝方塊 ⊕ 5 mm 圓角）。
  理由：MoveIt 無法把網格放大 5 mm；方塊 ⊕ 5 mm（圓角 primitive）MoveIt 可以放，且方塊包住網格 → 方塊 ⊕ 5 mm 包住網格 ⊕ 5 mm（保證 5 mm）。
  幾何檢查與 MoveIt 直線段（faithful_v6_gg）用同一個形狀。目標物仍 GT 網格 0；其他物體仍外框方塊 ⊕ 3 cm；預備點期間仍全部方塊 ⊕ 3 cm。
〔o3 原說明〕grasp_gg_o3.py — G-G：其他物體 3 cm、支撐物 5 mm（SPEC_gg_other_3cm.md §5；使用者 2026-11-24「gg對其他物體就是要3cm」「a照原規則 ba」「是」）。★ 新檔；舊檔不改。
在 grasp_oracle_gg_convex_tri（及其 _rel／_top／_seq 包裝）載入後呼叫 patch()。

每次夾取／放置先設 CTX（入口包一層）：
  夾取：x＝目標，S＝x 的支撐物（sg["on"][x][z]）；放置：x＝夾著的物體，S＝{目的物 j}（放桌上＝空）。
  rad(z)：z＝x → 0；z∈S → R_SUP 5 mm；其他 → R_OTH 3 cm。
  形狀：x、S＝GT 網格（同 gt_shapes）；其他物體＝外框方塊（faithful_v4_box.bbox_of，＝faithful_v5_round 圓角方塊的同一個方塊）的三角網格。
換掉的地方（都是呼叫時查的模組名稱）：
  HU.obs → obs_r（每項帶 r；斷言 GT 網格＋平移＝目前網格外框，同原）。
  CA.first_contact／free_at／first_free → 帶 r 版（＝grasp_gt_mesh_ca 版，距離改「fcl 距離 − r」；在裡面（winding）＝碰；r＞0 時距離 ≤ r＝碰）。
  GT.tri → tri_r（其他物體回方塊三角網格）。
  grasp_convex_grasp_tri.pair_intervals → 每個物體項 blocked_r(r＝rad)（外框候選範圍各放大 r；grasp_tri_pairs_v3.pair_interval 帶 r；內部空隙同原）；桌子同原。
  夾取入口 grasp_oracle_pp_closedform._g0、放置入口 OB._place0 各包一層設 CTX；CTX 沒設 → raise。
  預備點／退出距離（LA.d_pick2／d_place2）：所有物體都用外框方塊＋3 cm（與 faithful_v5_round RRT 場景一致；2026-11-24 使用者「是」）。
"""
import time

import fcl
import numpy as np
import trimesh

import grasp_hull_ca as CA
import grasp_gt_mesh_ca as GM
import grasp_tri_pairs_v3 as TP2
import faithful_v4_box as F4

R_SUP, R_OTH = 0.005, 0.03
CTX = {}
PREP = False   # 預備點／退出距離計算中（見 patch 內 _prep）
_BOX = {}
TOL, MAXIT, _REQ = CA.TOL, CA.MAXIT, CA._REQ


def rad(lab):
    if not CTX:
        raise RuntimeError("CTX 未設定")
    z = int(lab[1:])
    return 0.0 if z == CTX["x"] else (R_SUP if z in CTX["S"] else R_OTH)


def box_shape(sc, z, S):
    """GT 網格（原位）的外框方塊三角網格；同 faithful_v4_box.bbox_of。"""
    key = (sc, int(z))
    if key not in _BOX:
        c, R, sz = F4.bbox_of(S.V)
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = c
        b = trimesh.creation.box(extents=sz, transform=T)
        _BOX[key] = GM.MeshShape(np.asarray(b.vertices, float), np.asarray(b.faces, np.int64), f"O{z}")
    return _BOX[key]


class ObstaclesR:
    def __init__(self, items, r, table):
        self.items, self.r, self.table = items, dict(r), table

    def __add__(self, other):
        o = ObstaclesR(self.items + other.items, {**self.r, **other.r}, None)
        if self.table is not None and other.table is not None and self.table is not other.table:
            raise ValueError("兩組都有桌子")
        o.table = self.table if self.table is not None else other.table
        return o


def _margin(M, d, w, obs):
    best, by = np.inf, None
    for lab, S, off, o in obs.items:
        if GM._inside(M, d, w, S, off):
            return 0.0, lab
        x = fcl.distance(M.o, o, fcl.DistanceRequest(), fcl.DistanceResult()) - obs.r[lab]
        if x < best:
            best, by = x, lab
    if obs.table is not None:
        o, r = obs.table
        x = fcl.distance(M.o, o, fcl.DistanceRequest(), fcl.DistanceResult()) - r
        if x < best:
            best, by = x, "table"
    return best, by


def first_contact(body, w, obs, d_start, d_low, M=None):
    t0 = time.perf_counter(); w = np.asarray(w, float); M = M or GM._Moving(body)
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
    w = np.asarray(w, float); M = M or GM._Moving(body); M.at(d, w)
    for lab, S, off, o in obs.items:
        if fcl.collide(M.o, o, _REQ(), fcl.CollisionResult()) > 0 or GM._inside(M, d, w, S, off):
            return False, lab
        r = obs.r[lab]
        if r > 0 and fcl.distance(M.o, o, fcl.DistanceRequest(), fcl.DistanceResult()) - r <= 0:
            return False, lab
    if obs.table is not None:
        o, r = obs.table
        if fcl.distance(M.o, o, fcl.DistanceRequest(), fcl.DistanceResult()) - r <= 0:
            return False, "table"
    return True, None


def first_free(parts, w, d0, d_far):
    """＝grasp_gt_mesh_ca.first_free（只換成本檔的 free_at／first_contact）。"""
    t0 = time.perf_counter(); w = np.asarray(w, float)
    Ms = [(pl, GM._Moving(b), obs) for pl, b, obs in parts]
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


def blocked_r(P, M, w, d0, d_far, r):
    """＝grasp_tri_pairs_v3.blocked，外框候選範圍各放大 r、pair_interval 帶 r。r＝0 時與原函式相同。"""
    t0 = time.perf_counter(); w = np.asarray(w, float)
    a, b = TP2.slab_ranges(P, M.lo - r, M.hi + r, w)
    cand = np.nonzero((a <= b) & (b >= d0) & (a <= d_far))[0]
    I, st, ng = [], 0, 0
    for i in cand:
        iv, k, g = TP2.pair_interval(P, M.ob(int(i)), float(a[i]), float(b[i]), w, d0, d_far, r=r); st += k; ng += g
        if iv is not None:
            I.append(iv)
    C = TP2.merge(I)
    edges = [d0] + [x for iv in C for x in iv] + [d_far]
    gaps = [(edges[j], edges[j + 1]) for j in range(0, len(edges), 2) if edges[j + 1] > edges[j]]
    gw = TP2.winding(M.V, M.F, np.array([P.V[0] + 0.5 * (g0 + g1) * w for g0, g1 in gaps])) if gaps else np.zeros(0)
    Bk = TP2.merge(C + [g for g, x in zip(gaps, gw) if x > 0.5])
    return dict(blocked=Bk, n_cand=int(len(cand)), n_contact=len(I), n_graze=ng, n_gap=len(gaps), gap_w=gw.tolist(), steps=st,
                t=time.perf_counter() - t0)


def patch():
    import grasp_oracle_gg_convex_tri as GT
    import grasp_convex_grasp_tri as CGT
    import grasp_convex_grasp_v4 as G4
    import grasp_oracle_pp_closedform as PCF
    import grasp_oracle_g17h_lazy_mm2_sgw_fast_box as OB
    import grasp_lazy_seq as SEQ
    import grasp_place_release as PR
    HU = GT.HU
    if CA.first_contact is not GM.first_contact or CA.free_at is not GM.free_at or CA.first_free is not GM.first_free:
        raise RuntimeError("CA 不是 grasp_gt_mesh_ca 版")
    if PCF._g0 is not SEQ.grasp_lazy_seq or OB._place0 is not PR.place3:
        raise RuntimeError(f"入口不符：{PCF._g0} {OB._place0}")
    if HU.shapes is not GT.gt_shapes:
        raise RuntimeError("HU.shapes 不是 gt_shapes")

    def shape_of(z):
        sc = HU.CUR["scene"]; S = GT.gt_shapes(sc)[int(z)]
        return S if (rad(f"O{z}") == 0.0 and not PREP) else box_shape(sc, z, S)   # o4：只有目標物用 GT 網格

    def obs_r(zs, table=None, extra=None):
        extra = extra or {}; sc = HU.CUR["scene"]
        items, r = [], {}
        for z in zs:
            lab = f"O{z}"; S0 = GT.gt_shapes(sc)[int(z)]; o = HU.off(z, extra.get(int(z)))
            if int(z) not in extra and np.abs(S0.bounds + o - np.asarray(HU.CUR["m2"][int(z)].bounds, float)).max() > 1e-6:
                raise RuntimeError(f"{lab}: GT 網格＋平移 ≠ 目前網格外框")
            S = shape_of(z)
            items.append((lab, S, np.asarray(o, float), fcl.CollisionObject(CA.bvh(S.V + o, S.F), fcl.Transform())))
            r[lab] = R_OTH if PREP else rad(lab)
        t = None
        if table is not None:
            _, lo, hi = GT.GLA.TABLE_BOX
            t = (fcl.CollisionObject(fcl.Box(*(np.asarray(hi) - np.asarray(lo))), fcl.Transform(np.eye(3), (np.asarray(lo) + np.asarray(hi)) / 2)), float(table))
        return ObstaclesR(items, r, t)

    _TRI = {}

    def tri_r(sc, z):
        o = HU.off(z); S = shape_of(z); key = (sc, int(z), S is GT.gt_shapes(sc)[int(z)], tuple(np.round(o, 12)))
        if key not in _TRI:
            _TRI[key] = TP2.TriMesh(S.V + o, S.F)
        return _TRI[key]

    def pair_intervals_r(pieces, meshes, boxes, w, d0, d_far):
        w = np.asarray(w, float)
        I, who, n, st, ng = [], [], 0, 0, 0
        for i, P in enumerate(pieces):
            for lab, M in meshes:
                res = blocked_r(P, M, w, d0, d_far, rad(lab))
                n += res["n_cand"]; st += res["steps"]; ng += res["n_graze"]
                for iv in res["blocked"]:
                    I.append(iv); who.append((i, lab))
        if boxes:
            Ib, wb, nb, sb = G4.pair_intervals(pieces, boxes, w, d0, d_far)
            I += [tuple(x) for x in Ib]; who += wb; n += nb; st += sb
        return (np.array(I, float) if I else np.zeros((0, 2))), who, n, st, ng

    # 2026-11-24 加（使用者「是」；o3_subset20 stkb6_scene0423 RRT 終點＝預備點在 RRT 場景〔全部物體圓角方塊 3 cm〕判碰目標 O2）：
    # 預備點／退出距離（LA.d_pick2＝HU.d_pick_hull、LA.d_place2＝HU.d_place_hull）期間 PREP＝True → 所有物體（含目標、支撐、目的物）都用外框方塊＋3 cm，
    # 與 faithful_v5_round 的 RRT 場景一致（同舊規則 solve_d 對全部物體 3 cm）。
    LA = GT.LA
    if LA.d_pick2 is not HU.d_pick_hull or LA.d_place2 is not HU.d_place_hull:
        raise RuntimeError("LA.d_pick2／d_place2 不是 hull 版")
    dp0, dl0 = LA.d_pick2, LA.d_place2

    def _prep(f):
        def g(*a, **k):
            global PREP
            if PREP:
                raise RuntimeError("PREP 重入")
            PREP = True
            try:
                return f(*a, **k)
            finally:
                PREP = False
        return g

    LA.d_pick2, LA.d_place2 = _prep(dp0), _prep(dl0)
    g0, p0 = PCF._g0, OB._place0

    def grasp_ctx(S, Gr, x, present, sg, *a, **k):
        CTX.clear(); CTX.update(x=int(x), S={int(z) for z in present if sg["on"][x][z]})
        try:
            return g0(S, Gr, x, present, sg, *a, **k)
        finally:
            CTX.clear()

    def place_ctx(S, x, present, meshes, objs_all, q0, grip, dd):
        b = OB._DEST.get("b")
        CTX.clear(); CTX.update(x=int(x), S=set() if b is None else {int(b[1:])})
        try:
            return p0(S, x, present, meshes, objs_all, q0, grip, dd)
        finally:
            CTX.clear()

    HU.obs = obs_r
    CA.first_contact, CA.free_at, CA.first_free = first_contact, free_at, first_free
    GT.tri = tri_r
    CGT.pair_intervals = pair_intervals_r
    PCF._g0 = grasp_ctx
    OB._place0 = place_ctx
    if OB.grasp_box.__globals__["_grasp0"].__globals__["_g0"] is not grasp_ctx or OB.place_box.__globals__["_place0"] is not place_ctx:
        raise RuntimeError("入口替換失敗")
