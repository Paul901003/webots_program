"""prep_d_round.py — 交接點距離 d 的封閉式計算（使用者 2026-11-14「好」：用 FK＋網格直接算，不掃描、不試錯）。新檔，原檔不改。

問題：剛體（夾爪碰撞網格，及夾著的物體方塊）在 d＝0 時位於夾取／放置姿態，沿 w＝−u 平移 d（姿態不變）。
  求最小 d ≥ d_min，使剛體與每個障礙物方塊 B 的歐式距離 ≥ r（r＝3 cm），且最低點 ≥ 桌面＋r（TABLE_PAD 每面外推 r，桌面遠大於夾爪，只有頂面有作用）。
  「與 B 距離 < r」⇔「與 B⊕r（圓角方塊）相交」。

做法（封閉式，向量化，沒有迭代）：
  對每個三角形 T 與每個方塊 B，{d : dist(T+dw, B) < r} 是一個開區間（T、B 皆凸 → 距離對 d 為凸函數）。區間端點＝某對幾何特徵距離剛好 = r 的時刻，
  一般位置下只有四類（其餘接觸型態只在平行等退化情況出現，此時同一時刻下列某類也成立）：
    V   T 的頂點 ↔ B⊕r 表面：射線對 3 個單軸加長方塊（slab）、12 個圓柱（二次式）、8 個球（二次式）的進出時刻
    EE  T 的邊 ↔ B 的稜：兩直線距離 = r（d 的一次式），兩最近點須落在兩線段內
    CE  B 的角 ↔ T 的邊：點到直線距離 = r（d 的二次式），投影須落在線段內
    CF  B 的角 ↔ T 的面：點到平面距離 = r（d 的一次式），投影須落在三角形內
  T 的區間＝這些時刻的 [最小, 最大]。所有三角形 × 所有方塊的區間取聯集，答案＝不在任何區間內的最小 d ≥ d_min（照 lo 排序走一遍）。
  答案落在某區間的右端點時，該處距離剛好 = r（邊界）；另加 EPS_D（0.01 mm），只為避免浮點誤差讓邊界上的姿態被判成碰撞，非安全餘量。
手臂其餘 link（wrist_2 以前）不隨 tool0 剛體平移，不在此計算，由 IK 後的 MoveIt 檢查負責。
⚠ 題目設計不夠嚴謹，暫時驗證。
"""
import numpy as np

EPS_D = 1e-5
LOOP = False                                   # True＝用逐特徵迴圈版（只供比對）


def _roots(a, b, c):
    """a t² + b t + c = 0 的兩實根（無實根或 a≈0 → nan）。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        disc = b * b - 4 * a * c
        s = np.sqrt(disc)
        t1, t2 = (-b - s) / (2 * a), (-b + s) / (2 * a)
    bad = (disc < 0) | (np.abs(a) < 1e-18)
    return np.where(bad, np.nan, t1), np.where(bad, np.nan, t2)


def _slab(P, w, half):
    """點 P（N,3）沿 w，進出軸對齊方塊 |x_i| ≤ half_i 的區間；空 → (nan, nan)。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - P) / w; t2 = (half - P) / w
    par = np.abs(w) < 1e-15
    lo = np.minimum(t1, t2); hi = np.maximum(t1, t2)
    if par.any():
        inside = np.abs(P[:, par]) <= half[par]
        lo[:, par] = np.where(inside, -np.inf, np.inf); hi[:, par] = np.where(inside, np.inf, -np.inf)
    a, b = lo.max(1), hi.min(1)
    ok = a <= b
    return np.where(ok, a, np.nan), np.where(ok, b, np.nan)


def vertex_intervals(P, w, h, r):
    """P：方塊座標（中心原點、半邊長 h）下的點。回 (lo, hi)：點進出 B⊕r 的時刻（不相交 → nan）。"""
    LO, HI = [], []
    for i in range(3):                                           # 3 個單軸加長方塊
        hh = h.copy(); hh[i] += r
        a, b = _slab(P, w, hh); LO.append(a); HI.append(b)
    for i in range(3):                                           # 12 個圓柱（沿軸 i 的稜）
        j, k = [x for x in range(3) if x != i]
        with np.errstate(divide="ignore", invalid="ignore"):
            if abs(w[i]) < 1e-15:
                ins = np.abs(P[:, i]) <= h[i]
                si_lo = np.where(ins, -np.inf, np.nan); si_hi = np.where(ins, np.inf, np.nan)
            else:
                t1 = (-h[i] - P[:, i]) / w[i]; t2 = (h[i] - P[:, i]) / w[i]
                si_lo, si_hi = np.minimum(t1, t2), np.maximum(t1, t2)
        for sj in (-1, 1):
            for sk in (-1, 1):
                dj = P[:, j] - sj * h[j]; dk = P[:, k] - sk * h[k]
                a = w[j] ** 2 + w[k] ** 2
                if a < 1e-18:                                    # 平行於圓柱軸：圓柱內 → 由 slab 決定
                    inside = dj ** 2 + dk ** 2 <= r * r
                    c_lo = np.where(inside, -np.inf, np.nan); c_hi = np.where(inside, np.inf, np.nan)
                else:
                    c_lo, c_hi = _roots(np.full(len(P), a), 2 * (dj * w[j] + dk * w[k]), dj ** 2 + dk ** 2 - r * r)
                lo = np.fmax(c_lo, si_lo); hi = np.fmin(c_hi, si_hi)
                bad = np.isnan(c_lo) | np.isnan(si_lo) | (lo > hi)
                LO.append(np.where(bad, np.nan, lo)); HI.append(np.where(bad, np.nan, hi))
    for sx in (-1, 1):                                           # 8 個球
        for sy in (-1, 1):
            for sz in (-1, 1):
                D = P - np.array([sx, sy, sz]) * h
                a, b = _roots(np.full(len(P), w @ w), 2 * D @ w, (D * D).sum(1) - r * r)
                LO.append(a); HI.append(b)
    LO, HI = np.stack(LO, 1), np.stack(HI, 1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmin(LO, 1), np.nanmax(HI, 1)


def _box_feats(h):
    C = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h      # 8 角
    E = []                                                        # 12 稜：(中點, 軸 i, 半長)
    for i in range(3):
        j, k = [x for x in range(3) if x != i]
        for sj in (-1, 1):
            for sk in (-1, 1):
                m = np.zeros(3); m[j] = sj * h[j]; m[k] = sk * h[k]; E.append((m, i, h[i]))
    return C, E


def tri_box_intervals_loop(P, F, Eu, FE, w, h, r):
    """逐特徵迴圈版（第一版，保留供比對向量化版結果用）。"""
    """P：頂點（方塊座標）、F：三角形（M,3）、Eu：唯一邊（K,2）、FE：每個三角形的 3 條邊在 Eu 的索引（M,3）。
    回 (lo, hi)（M,）：每個三角形與 B⊕r 相交的 d 區間（不相交 → nan）。"""
    vlo, vhi = vertex_intervals(P, w, h, r)
    C, BE = _box_feats(h)
    K = len(Eu)
    P0 = P[Eu[:, 0]]; A = P[Eu[:, 1]] - P0                        # 邊：P0 + α A，α∈[0,1]
    elo = np.full(K, np.nan); ehi = np.full(K, np.nan)

    def acc(lo_arr, hi_arr, t, ok):
        t = np.where(ok, t, np.nan)
        with np.errstate(invalid="ignore"):
            return np.fmin(lo_arr, np.nanmin(t, 1) if t.ndim > 1 else t), np.fmax(hi_arr, np.nanmax(t, 1) if t.ndim > 1 else t)

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # EE：T 的邊 × 12 稜
        for m, i, hl in BE:
            e = np.zeros(3); e[i] = 1.0
            n = np.cross(A, e); nn = np.linalg.norm(n, axis=1)
            ok0 = nn > 1e-12 * np.linalg.norm(A, axis=1)
            nh = n / np.where(ok0, nn, 1.0)[:, None]
            s0 = ((P0 - m) * nh).sum(1); ds = nh @ w
            for sgn in (-1, 1):
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (sgn * r - s0) / ds
                D = P0 + t[:, None] * w - m                       # 最近點：min |D + αA − βe|
                aa = (A * A).sum(1); ae = A[:, i]; da = (D * A).sum(1); de = D[:, i]
                det = aa - ae * ae
                with np.errstate(divide="ignore", invalid="ignore"):
                    al = (-da + ae * de) / det                    # ∂/∂α、∂/∂β = 0 的解（e 為單位向量）
                be = ae * al + de
                ok = ok0 & (np.abs(ds) > 1e-15) & (al >= 0) & (al <= 1) & (np.abs(be) <= hl)
                elo, ehi = acc(elo, ehi, t, ok)
        # CE：8 角 × T 的邊
        aa = (A * A).sum(1); an = A / np.sqrt(aa)[:, None]
        wp = w[None] - (an @ w)[:, None] * an                     # w⊥（K,3）
        for c in C:
            D0 = c - P0; D0p = D0 - (D0 * an).sum(1)[:, None] * an
            t1, t2 = _roots((wp * wp).sum(1), -2 * (D0p * wp).sum(1), (D0p * D0p).sum(1) - r * r)
            for t in (t1, t2):
                al = ((D0 - t[:, None] * w) * A).sum(1) / aa
                elo, ehi = acc(elo, ehi, t, (al >= 0) & (al <= 1))
        # CF：8 角 × T 的面
        A0 = P[F[:, 0]]; e1 = P[F[:, 1]] - A0; e2 = P[F[:, 2]] - A0
        nf = np.cross(e1, e2); nfn = np.linalg.norm(nf, axis=1); okf = nfn > 1e-15
        nh = nf / np.where(okf, nfn, 1.0)[:, None]; dw = nh @ w
        g11 = (e1 * e1).sum(1); g12 = (e1 * e2).sum(1); g22 = (e2 * e2).sum(1); gd = g11 * g22 - g12 * g12
        flo = np.full(len(F), np.nan); fhi = np.full(len(F), np.nan)
        for c in C:
            s0 = ((c - A0) * nh).sum(1)
            for sgn in (-1, 1):
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (s0 - sgn * r) / dw
                X = c - t[:, None] * w - sgn * r * nh - A0
                x1 = (X * e1).sum(1); x2 = (X * e2).sum(1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    b_ = (g22 * x1 - g12 * x2) / gd; g_ = (g11 * x2 - g12 * x1) / gd
                ok = okf & (np.abs(dw) > 1e-15) & (b_ >= 0) & (g_ >= 0) & (b_ + g_ <= 1)
                flo, fhi = acc(flo, fhi, t, ok)
        lo = np.nanmin(np.stack([vlo[F[:, 0]], vlo[F[:, 1]], vlo[F[:, 2]], elo[FE[:, 0]], elo[FE[:, 1]], elo[FE[:, 2]], flo], 1), 1)
        hi = np.nanmax(np.stack([vhi[F[:, 0]], vhi[F[:, 1]], vhi[F[:, 2]], ehi[FE[:, 0]], ehi[FE[:, 1]], ehi[FE[:, 2]], fhi], 1), 1)
    return lo, hi



def _d(a, b):
    return np.einsum("...k,...k->...", a, b)


def tri_box_intervals(P, F, Eu, FE, w, h, r):
    """P：頂點（方塊座標）、F：三角形（M,3）、Eu：唯一邊（K,2）、FE：每個三角形的 3 條邊在 Eu 的索引（M,3）。
    回 (lo, hi)（M,）：每個三角形與 B⊕r 相交的 d 區間（不相交 → nan）。與 tri_box_intervals_loop 相同公式，一次向量化。"""
    import warnings
    vlo, vhi = vertex_intervals(P, w, h, r)
    C, BE = _box_feats(h)
    M_ = np.array([m for m, _, _ in BE]); ix = np.array([i for _, i, _ in BE]); HL = np.array([x for _, _, x in BE])
    Eb = np.eye(3)[ix]                                            # (12,3) 稜方向
    P0 = P[Eu[:, 0]]; A = P[Eu[:, 1]] - P0; aa = _d(A, A)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        # EE（K,12）
        n = np.cross(A[:, None], Eb[None]); nn = np.linalg.norm(n, axis=-1)
        ok0 = nn > 1e-12 * np.sqrt(aa)[:, None]
        nh = n / np.where(ok0, nn, 1.0)[..., None]
        s0 = _d(P0[:, None] - M_[None], nh); ds = nh @ w
        T, OK = [], []
        for sgn in (-1, 1):
            t = (sgn * r - s0) / ds
            D = P0[:, None] + t[..., None] * w - M_[None]
            ae = A[:, ix]; da = _d(D, A[:, None]); de = _d(D, Eb[None])
            al = (-da + ae * de) / (aa[:, None] - ae * ae); be = ae * al + de
            T.append(t); OK.append(ok0 & (np.abs(ds) > 1e-15) & (al >= 0) & (al <= 1) & (np.abs(be) <= HL[None]))
        # CE（K,8）
        an = A / np.sqrt(aa)[:, None]; wp = w[None] - (an @ w)[:, None] * an
        D0 = C[None] - P0[:, None]; D0p = D0 - _d(D0, an[:, None])[..., None] * an[:, None]
        t1, t2 = _roots(_d(wp, wp)[:, None] * np.ones(8), -2 * _d(D0p, wp[:, None]), _d(D0p, D0p) - r * r)
        for t in (t1, t2):
            al = _d(D0 - t[..., None] * w, A[:, None]) / aa[:, None]
            T.append(t); OK.append((al >= 0) & (al <= 1))
        Te = np.concatenate([np.where(o, t, np.nan) for t, o in zip(T, OK)], 1)
        elo, ehi = np.nanmin(Te, 1), np.nanmax(Te, 1)
        # CF（M,8）
        A0 = P[F[:, 0]]; e1 = P[F[:, 1]] - A0; e2 = P[F[:, 2]] - A0
        nf = np.cross(e1, e2); nfn = np.linalg.norm(nf, axis=1); okf = nfn > 1e-15
        nh = nf / np.where(okf, nfn, 1.0)[:, None]; dw = nh @ w
        g11, g12, g22 = _d(e1, e1), _d(e1, e2), _d(e2, e2); gd = g11 * g22 - g12 * g12
        s0 = _d(C[None] - A0[:, None], nh[:, None]); Tf = []
        for sgn in (-1, 1):
            t = (s0 - sgn * r) / dw[:, None]
            X = C[None] - t[..., None] * w - sgn * r * nh[:, None] - A0[:, None]
            x1, x2 = _d(X, e1[:, None]), _d(X, e2[:, None])
            b_ = (g22[:, None] * x1 - g12[:, None] * x2) / gd[:, None]; g_ = (g11[:, None] * x2 - g12[:, None] * x1) / gd[:, None]
            ok = okf[:, None] & (np.abs(dw) > 1e-15)[:, None] & (b_ >= 0) & (g_ >= 0) & (b_ + g_ <= 1)
            Tf.append(np.where(ok, t, np.nan))
        Tf = np.concatenate(Tf, 1); flo, fhi = np.nanmin(Tf, 1), np.nanmax(Tf, 1)
        lo = np.nanmin(np.stack([vlo[F[:, 0]], vlo[F[:, 1]], vlo[F[:, 2]], elo[FE[:, 0]], elo[FE[:, 1]], elo[FE[:, 2]], flo], 1), 1)
        hi = np.nanmax(np.stack([vhi[F[:, 0]], vhi[F[:, 1]], vhi[F[:, 2]], ehi[FE[:, 0]], ehi[FE[:, 1]], ehi[FE[:, 2]], fhi], 1), 1)
    return lo, hi


class Body:
    """剛體在 d＝0 的世界座標頂點 V、三角形 F、唯一邊 Eu、每面的邊索引 FE。"""

    def __init__(self, V, F, Eu, FE):
        self.V, self.F, self.Eu, self.FE = (np.array(V, float), np.array(F, np.int64), np.array(Eu, np.int64), np.array(FE, np.int64))

    @staticmethod
    def concat(bodies):
        V, F, Eu, FE, o = [], [], [], [], 0
        for b in bodies:
            V.append(b.V); F.append(b.F + o); FE.append(b.FE + sum(len(x) for x in Eu)); Eu.append(b.Eu + o); o += len(b.V)
        return Body(np.concatenate(V), np.concatenate(F), np.concatenate(Eu), np.concatenate(FE))


def body_from_trimesh(m, T):
    V = (np.c_[np.asarray(m.vertices, float), np.ones(len(m.vertices))] @ T.T)[:, :3]
    return Body(V, np.asarray(m.faces, int), np.asarray(m.edges_unique, int), np.asarray(m.faces_unique_edges, int))


def body_from_box(ax, lo, hi):
    """grasp_g17e.BBox 形式（ax 列＝軸、lo/hi＝軸座標範圍）→ 12 三角形的方塊剛體。"""
    import trimesh
    m = trimesh.creation.box(hi - lo)
    T = np.eye(4); T[:3, :3] = ax.T; T[:3, 3] = ax.T @ ((lo + hi) / 2)
    return body_from_trimesh(m, T)


def intervals(body, w, boxes, r):
    """body 沿 w 平移，對每個方塊 (ax, lo, hi) 的禁止區間（陣列 (n,2)，只回非空者）。"""
    out = []
    Tc = body.V[body.F].mean(1); rho = np.linalg.norm(body.V[body.F] - Tc[:, None], axis=2).max(1)   # 三角形中心、外接半徑
    for ax, lo, hi in boxes:
        c = (lo + hi) / 2; h = (hi - lo) / 2
        # 保守預篩選（只省時間，不改結果）：三角形含於「中心 Tc、半徑 rho 的球」；球心沿 w 的直線若不穿過「方塊每面外推 rho＋r 的方塊」，
        # 三角形任何時刻都離方塊 > r（方塊⊕球(rho＋r) 含於該外推方塊）。
        Pc = Tc @ ax.T - c; wb_ = ax @ w; half = h[None] + (rho + r + 1e-9)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-half - Pc) / wb_; t2 = (half - Pc) / wb_
        par = np.abs(wb_) < 1e-15
        lo_ = np.where(par, np.where(np.abs(Pc) <= half, -np.inf, np.inf), np.minimum(t1, t2))
        hi_ = np.where(par, np.where(np.abs(Pc) <= half, np.inf, -np.inf), np.maximum(t1, t2))
        keep = lo_.max(1) <= hi_.min(1)
        if not keep.any():
            continue
        Fs = body.F[keep]; vid = np.unique(Fs); vmap = np.full(len(body.V), -1); vmap[vid] = np.arange(len(vid))
        eid = np.unique(body.FE[keep]); emap = np.full(len(body.Eu), -1); emap[eid] = np.arange(len(eid))
        P = body.V[vid] @ ax.T - c; wb = ax @ w
        l, u = (tri_box_intervals_loop if LOOP else tri_box_intervals)(P, vmap[Fs], vmap[body.Eu[eid]], emap[body.FE[keep]], wb, h, r)
        ok = ~np.isnan(l)
        out.append(np.stack([l[ok], u[ok]], 1))
    return np.concatenate(out) if out else np.zeros((0, 2))


def table_interval(body, w, z_top, r):
    zmin = float(body.V[:, 2].min())
    if zmin >= z_top + r and w[2] >= 0:
        return np.zeros((0, 2))
    if w[2] <= 1e-15:
        return np.array([[-np.inf, np.inf]])
    return np.array([[-np.inf, (z_top + r - zmin) / w[2]]])


def min_clear(I, d_min):
    """不在任何開區間 (lo, hi) 內的最小 d ≥ d_min；回 (d, 決定 d 的區間索引或 None)。"""
    d, who = float(d_min), None
    for idx in np.argsort(I[:, 0], kind="stable"):
        lo, hi = I[idx]
        if lo >= d:
            break
        if hi > d:
            d, who = float(hi) + EPS_D, int(idx)
    if not np.isfinite(d):
        return None, who
    return d, who
