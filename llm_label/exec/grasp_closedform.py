#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_closedform.py — 固定夾取位置下，夾爪 link 從全開合到 FMAX，第一次碰到網格的角度（直接解，不逐格試）。

規格：llm_label/experiments/task_design_20261115/SPEC_grasp_closedform.md §2、§3 E/G（2026-11-20，使用者「好」）。
★ 新檔；grasp_lazy_approach.py、grasp_g17f.py 皆不改。

原理（F1，gripper_kin.motion_coef）：link 上任一點 x(q) = A + B cos q + C sin q。第一次接觸必為三類特徵對之一：
  V-F 手指頂點落在網格三角形平面：n·(x(q) − a) = 0
  F-V 網格頂點落在手指三角形平面：n(q)·(X − x₁(q)) = 0（n(q)＝轉動後法向量）
  E-E 手指邊與網格邊共面：(x₁(q) − a)·((x₂(q) − x₁(q)) × (b − a)) = 0
三者皆為 cos q、sin q 的至多二次式 → 在 5 個等分角取值精確解出係數（基底 1, cos q, sin q, cos 2q, sin 2q）
→ 代 t = tan(q/2) 成四次多項式 → companion 矩陣特徵值求 (0, FMAX] 內實根 → 檢查該角度下接觸點落在兩特徵內
（重心座標／線段參數 ∈ [0,1]，容差 1e-7）→ 全部有效根取最小。
剔除（只為省計算，保證不漏）：link 在 [0, FMAX] 的位置外框用區間算術（cos∈[cos FMAX,1]、sin∈[0,sin FMAX]）求得，外框外的網格特徵不算。
驗證：experiments/task_design_20261115/closedform/verify_v1_contact.py（V1，對照 fcl q*±1e-6）。
"""
import numpy as np

QS5 = np.arange(5) * 2 * np.pi / 5
_BINV = np.linalg.inv(np.stack([np.ones(5), np.cos(QS5), np.sin(QS5), np.cos(2 * QS5), np.sin(2 * QS5)], 1))
TOL_IN = 1e-7
EE_CHUNK = 200000


def poly_roots(vals, fmax):
    """vals (N,5)：各特徵對在 QS5 的函數值 → 回 (對的索引, q) 所有 (0, fmax] 內實根、係數全 0 的對數。"""
    k = vals @ _BINV.T
    a = np.stack([k[:, 0] - k[:, 1] + k[:, 3], 2 * k[:, 2] - 4 * k[:, 4], 2 * k[:, 0] - 6 * k[:, 3], 2 * k[:, 2] + 4 * k[:, 4],
                  k[:, 0] + k[:, 1] + k[:, 3]], 1)          # t⁴..t⁰（乘上 (1+t²)²）
    sc = np.abs(a).max(1); deg0 = sc < 1e-15; a = a / np.where(deg0, 1, sc)[:, None]
    tmax = np.tan(fmax / 2); P, Q = [], []
    lead = np.argmax(np.abs(a) > 1e-12, 1)
    for l in range(4):
        idx = np.where(~deg0 & (lead == l))[0]
        if not len(idx):
            continue
        c = a[idx, l:] / a[idx, l:l + 1]; n = 4 - l
        M = np.zeros((len(idx), n, n)); M[:, 0, :] = -c[:, 1:]
        if n > 1:
            M[:, np.arange(1, n), np.arange(n - 1)] = 1
        r = np.linalg.eigvals(M)
        ok = (np.abs(r.imag) < 1e-9) & (r.real > 0) & (r.real <= tmax + 1e-12)
        ii, jj = np.where(ok); P.append(idx[ii]); Q.append(2 * np.arctan(r.real[ii, jj]))
    if not P:
        return np.zeros(0, int), np.zeros(0), int(deg0.sum())
    return np.concatenate(P), np.concatenate(Q), int(deg0.sum())


def bary_in(P, A, B, C, tol=TOL_IN):
    v0, v1, v2 = B - A, C - A, P - A
    d00, d01, d11, d20, d21 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1), (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    den = d00 * d11 - d01 ** 2; v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den
    return (v >= -tol) & (w >= -tol) & (v + w <= 1 + tol)


def swept_pieces(coef, link_mesh, fmax, K):
    """B 用（規格 §3）：link 從 0 合到 fmax 掃過的空間，切 K 段，每段一個凸塊（頂點陣列，座標＝coef 的座標系）。
    每個頂點在 [q0,q1] 走 x(q)=A+B cos q+C sin q（圓弧／其仿射像），被三角形 {x(q0), x(q1), 兩端切線交點} 包住；
    切線交點＝A+(B cos qm+C sin qm)/cos(Δ/2)，qm＝段中點、Δ＝段寬（Δ<π）。link 為凸 → 每個角度的 link ⊂ 這些點的凸包。"""
    import trimesh
    if not link_mesh.is_convex:
        raise RuntimeError("link 非凸，凸塊不保證包住")
    Pl = np.asarray(link_mesh.vertices, float)
    VA, VB, VC = (Pl @ M[:3, :3].T + M[:3, 3] for M in coef)
    out = []
    for q0, q1 in zip(np.linspace(0, fmax, K + 1)[:-1], np.linspace(0, fmax, K + 1)[1:]):
        qm, h = (q0 + q1) / 2, (q1 - q0) / 2
        pts = np.vstack([VA + VB * np.cos(q0) + VC * np.sin(q0), VA + VB * np.cos(q1) + VC * np.sin(q1),
                         VA + (VB * np.cos(qm) + VC * np.sin(qm)) / np.cos(h)])
        out.append((q0, q1, trimesh.convex.convex_hull(pts)))
    return out


def mesh_feats(m):
    return np.asarray(m.vertices, float), np.asarray(m.faces), np.asarray(m.edges_unique)


def first_contact(coef, link_mesh, hull, fmax):
    """coef＝gripper_kin.motion_coef 的 (M0, Mc, Ms)；link_mesh、hull＝trimesh。回 (q*, 類型, 統計)；不碰回 (inf, None, 統計)。"""
    Pl, Fm, Em = mesh_feats(link_mesh); X, F, E = mesh_feats(hull)
    VA, VB, VC = (Pl @ M[:3, :3].T + M[:3, 3] for M in coef)
    RA, RB, RC = (M[:3, :3] for M in coef)
    pos = lambda vi, q: VA[vi] + VB[vi] * np.cos(q)[:, None] + VC[vi] * np.sin(q)[:, None]
    c5, s5 = np.cos(QS5)[:, None, None], np.sin(QS5)[:, None, None]
    P5 = VA[None] + VB[None] * c5 + VC[None] * s5
    R5 = RA[None] + RB[None] * c5 + RC[None] * s5
    cr, sr = (np.cos(fmax), 1.0), (0.0, np.sin(fmax))
    lo = (VA + np.minimum(VB * cr[0], VB * cr[1]) + np.minimum(VC * sr[0], VC * sr[1])).min(0) - 1e-6
    hi = (VA + np.maximum(VB * cr[0], VB * cr[1]) + np.maximum(VC * sr[0], VC * sr[1])).max(0) + 1e-6
    fsel = np.where(np.all(X[F].max(1) >= lo, 1) & np.all(X[F].min(1) <= hi, 1))[0]
    esel = np.where(np.all(np.maximum(X[E[:, 0]], X[E[:, 1]]) >= lo, 1) & np.all(np.minimum(X[E[:, 0]], X[E[:, 1]]) <= hi, 1))[0]
    vsel = np.where(np.all((X >= lo) & (X <= hi), 1))[0]
    best_q, best_t = np.inf, None
    stat = dict(hull_sel=(len(fsel), len(esel), len(vsel)))
    # V-F
    tri = X[F[fsel]]; nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vi, fi = [a.ravel() for a in np.meshgrid(np.arange(len(Pl)), np.arange(len(fsel)), indexing="ij")]
    vals = np.einsum("qkj,kj->kq", P5[:, vi] - tri[fi, 0][None], nn[fi])
    pi, q, nd = poly_roots(vals, fmax)
    ok = bary_in(pos(vi[pi], q), *(tri[fi[pi], j] for j in range(3)))
    stat["VF"] = (len(vals), nd, len(q), int(ok.sum()))
    if ok.any():
        best_q, best_t = q[ok].min(), "VF"
    # F-V
    nm0 = np.cross(Pl[Fm[:, 1]] - Pl[Fm[:, 0]], Pl[Fm[:, 2]] - Pl[Fm[:, 0]])
    fj, xj = [a.ravel() for a in np.meshgrid(np.arange(len(Fm)), vsel, indexing="ij")]
    nq = np.einsum("qij,fj->qfi", R5, nm0)
    vals = np.einsum("qkj,qkj->kq", X[xj][None] - P5[:, Fm[fj, 0]], nq[:, fj])
    pi, q, nd = poly_roots(vals, fmax)
    ok = bary_in(X[xj[pi]], pos(Fm[fj[pi], 0], q), pos(Fm[fj[pi], 1], q), pos(Fm[fj[pi], 2], q))
    stat["FV"] = (len(vals), nd, len(q), int(ok.sum()))
    if ok.any() and q[ok].min() < best_q:
        best_q, best_t = q[ok].min(), "FV"
    # E-E（分塊）
    ea_all, eb_all = [a.ravel() for a in np.meshgrid(np.arange(len(Em)), esel, indexing="ij")]
    tot = [0, 0, 0, 0]
    for s0 in range(0, len(ea_all), EE_CHUNK):
        ea, eb = ea_all[s0:s0 + EE_CHUNK], eb_all[s0:s0 + EE_CHUNK]
        d1 = P5[:, Em[ea, 1]] - P5[:, Em[ea, 0]]; d2 = (X[E[eb, 1]] - X[E[eb, 0]])[None]
        vals = np.einsum("qkj,qkj->kq", P5[:, Em[ea, 0]] - X[E[eb, 0]][None], np.cross(d1, d2))
        pi, q, nd = poly_roots(vals, fmax)
        p1 = pos(Em[ea[pi], 0], q); dd1 = pos(Em[ea[pi], 1], q) - p1; p2 = X[E[eb[pi], 0]]; dd2 = X[E[eb[pi], 1]] - p2
        r = p1 - p2; a_ = (dd1 * dd1).sum(-1); e_ = (dd2 * dd2).sum(-1); b_ = (dd1 * dd2).sum(-1); c_ = (dd1 * r).sum(-1); f_ = (dd2 * r).sum(-1)
        den = a_ * e_ - b_ * b_; par = den > 1e-12 * a_ * e_
        s = (b_ * f_ - c_ * e_) / np.where(par, den, 1); t = (a_ * f_ - b_ * c_) / np.where(par, den, 1)
        ok = par & (s >= -TOL_IN) & (s <= 1 + TOL_IN) & (t >= -TOL_IN) & (t <= 1 + TOL_IN)
        tot = [tot[0] + len(vals), tot[1] + nd, tot[2] + len(q), tot[3] + int(ok.sum())]
        if ok.any() and q[ok].min() < best_q:
            best_q, best_t = q[ok].min(), "EE"
    stat["EE"] = tuple(tot)
    return float(best_q), best_t, stat
