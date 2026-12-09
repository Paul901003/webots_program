#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_hull_sweep.py — 剛體沿 w 平移時，與「體素實心形狀」相交的 d 區間（直接解，不逐格試）。★ 新檔（使用者 2026-11-22「B」：膨脹 1 顆、間距 0、網格直接解）。
形狀（Shape）：體素佔據 occ（bool 3D，index (i,j,k)↔世界 gm＋(i,j,k)·vs 起的 vs 立方體）＋其外表面網格（pp_shapes.voxel_surface，同 nodeXX.ply 的做法）。
禁止區間＝下列兩者聯集（剛體 d＝0 在原位、平移 d·w；與 prep_d_round.intervals 同格式 (n,2) 開區間）：
  1. 表面：每對「剛體三角形 T × 表面三角形 M」，T＋d·w 與 M 相交的 d 為一段區間（兩凸集的 Minkowski 差與直線之交），
     端點必為接觸事件之一：V-F（T 頂點落在 M 內）、F-V（M 頂點落在 T 內）、E-E（兩邊相交），皆為 d 的一次式 → 直接解，取有效事件最小～最大。
     預篩（只省時間）：投影到 ⊥w 平面，三角形外接圓不相交的對不算（cKDTree）。
  2. 內部：剛體頂點 p＋d·w 落在佔據體素內的 d 區間（直線與格面交點全部解出、依序判斷每段所在體素；精確）。
     剛體某三角形整個在實心內、不碰表面時，其頂點必在內 → 由 2 涵蓋。（形狀整個落在剛體內、不碰剛體表面者不計，同 prep_d_round.intervals。）
dilate(occ)：3×3×3 膨脹 1 顆（每方向至少 vs，角落最多 √3·vs）。
驗證：llm_label/experiments/task_design_20261115/closedform/verify_hull_sweep.py（V1 方塊＝PD.intervals r0、V2 任意體素＝合併方塊 PD.intervals r0）。
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "task_design_20261115"))
from pp_shapes import voxel_surface   # noqa: E402

TOL_B = 1e-9      # 重心座標／邊參數的容差（m 尺度下的無因次量）
TOL_DEN = 1e-12   # 分母（法向·w、行列式）小於此視為平行，該事件不存在（另兩類事件會給出端點）
CHUNK = 200000


class Shape:
    def __init__(self, occ, gm, vs, label=""):
        occ = np.asarray(occ, bool)
        idx = np.argwhere(occ)
        if not len(idx):
            raise ValueError(f"{label}: 空形狀")
        lo, hi = idx.min(0), idx.max(0) + 1
        self.occ = occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        self.gm = np.asarray(gm, float) + lo * vs; self.vs = float(vs); self.label = label
        V, F = voxel_surface(self.occ, self.gm, self.vs)
        self.V, self.F = V, F
        T = V[F]; self.T = T
        self.n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        self.c = T.mean(1); self.rho = np.linalg.norm(T - self.c[:, None], axis=2).max(1)
        self.n_vox = int(self.occ.sum())

    @property
    def bounds(self):
        return np.stack([self.gm, self.gm + np.array(self.occ.shape) * self.vs])


def dilate(occ):
    P = np.pad(np.asarray(occ, bool), 1)
    return binary_dilation(P, structure=np.ones((3, 3, 3), bool))


def _bary(X, A, B, C):
    """X 投影到三角形 ABC 平面的重心座標是否都 ∈ [−TOL, 1＋TOL]（X 已在平面上）。"""
    v0, v1, v2 = B - A, C - A, X - A
    d00 = (v0 * v0).sum(-1); d01 = (v0 * v1).sum(-1); d11 = (v1 * v1).sum(-1); d20 = (v2 * v0).sum(-1); d21 = (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    with np.errstate(divide="ignore", invalid="ignore"):
        b1 = (d11 * d20 - d01 * d21) / den; b2 = (d00 * d21 - d01 * d20) / den
    return (b1 >= -TOL_B) & (b2 >= -TOL_B) & (b1 + b2 <= 1 + TOL_B) & (np.abs(den) > 0)


def _pair_events(TB, nB, TM, nM, w):
    """TB、TM：(P,3,3) 對應的剛體／形狀三角形；回 (lo, hi)（P,），無事件 → nan。"""
    P = len(TB); lo = np.full(P, np.inf); hi = np.full(P, -np.inf)

    def acc(d, ok):
        nonlocal lo, hi
        d = np.where(ok, d, np.nan)
        with np.errstate(invalid="ignore"):
            lo = np.fmin(lo, d); hi = np.fmax(hi, d)
    # V-F：剛體頂點 p＋d·w 落在 M
    den = nM @ w
    okd = np.abs(den) > TOL_DEN * np.linalg.norm(nM, axis=1)
    for a in range(3):
        p = TB[:, a]
        with np.errstate(divide="ignore", invalid="ignore"):
            d = ((TM[:, 0] - p) * nM).sum(1) / den
        X = p + d[:, None] * w
        acc(d, okd & _bary(X, TM[:, 0], TM[:, 1], TM[:, 2]))
    # F-V：形狀頂點 q 落在 T＋d·w（⇔ q − d·w 在 T）
    den = nB @ w
    okd = np.abs(den) > TOL_DEN * np.linalg.norm(nB, axis=1)
    for b in range(3):
        q = TM[:, b]
        with np.errstate(divide="ignore", invalid="ignore"):
            d = ((q - TB[:, 0]) * nB).sum(1) / den
        Y = q - d[:, None] * w
        acc(d, okd & _bary(Y, TB[:, 0], TB[:, 1], TB[:, 2]))
    # E-E：p1＋α e1＋d w ＝ q1＋β e2
    for a in range(3):
        p1 = TB[:, a]; e1 = TB[:, (a + 1) % 3] - p1
        for b in range(3):
            q1 = TM[:, b]; e2 = TM[:, (b + 1) % 3] - q1
            r = q1 - p1
            # 解 [e1, w, −e2]·(α, d, β) ＝ r（Cramer）
            W = np.broadcast_to(w, e1.shape)
            det = (e1 * np.cross(W, -e2)).sum(1)
            scale = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
            ok = np.abs(det) > TOL_DEN * scale
            with np.errstate(divide="ignore", invalid="ignore"):
                al = (r * np.cross(W, -e2)).sum(1) / det
                d = (e1 * np.cross(r, -e2)).sum(1) / det
                be = (e1 * np.cross(W, r)).sum(1) / det
            acc(d, ok & (al >= -TOL_B) & (al <= 1 + TOL_B) & (be >= -TOL_B) & (be <= 1 + TOL_B))
    lo[~np.isfinite(lo)] = np.nan; hi[~np.isfinite(hi)] = np.nan
    return lo, hi


def _surface_intervals(body, w, S):
    TB = body.V[body.F]
    e1 = np.cross(w, [1.0, 0, 0] if abs(w[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(w, e1)
    Pj = np.stack([e1, e2], 1)
    cB = TB.mean(1); rB = np.linalg.norm(TB - cB[:, None], axis=2).max(1)
    tree = cKDTree(S.c @ Pj)
    nbr = tree.query_ball_point(cB @ Pj, r=rB + S.rho.max() + 1e-9)
    ib = np.repeat(np.arange(len(TB)), [len(x) for x in nbr])
    if not len(ib):
        return np.zeros((0, 2)), 0
    im = np.concatenate([np.asarray(x, int) for x in nbr if len(x)])
    keep = np.linalg.norm((cB[ib] - S.c[im]) @ Pj, axis=1) <= rB[ib] + S.rho[im] + 1e-9
    ib, im = ib[keep], im[keep]
    nB = np.cross(TB[:, 1] - TB[:, 0], TB[:, 2] - TB[:, 0])
    out = []
    for s in range(0, len(ib), CHUNK):
        a, b = ib[s:s + CHUNK], im[s:s + CHUNK]
        lo, hi = _pair_events(TB[a], nB[a], S.T[b], S.n[b], w)
        ok = ~np.isnan(lo)
        out.append(np.stack([lo[ok], hi[ok]], 1))
    return (np.concatenate(out) if out else np.zeros((0, 2))), len(ib)


def _inside_intervals(V, w, S):
    """頂點 V（N,3）沿 w：落在佔據體素內的 d 區間。"""
    ts = []
    for a in range(3):
        if abs(w[a]) < 1e-15:
            continue
        planes = S.gm[a] + np.arange(S.occ.shape[a] + 1) * S.vs
        ts.append((planes[None] - V[:, a:a + 1]) / w[a])
    if not ts:
        return np.zeros((0, 2))
    t = np.sort(np.concatenate(ts, 1), 1)
    mid = (t[:, :-1] + t[:, 1:]) / 2
    X = V[:, None] + mid[..., None] * w
    ijk = np.floor((X - S.gm) / S.vs).astype(np.int64)
    inb = ((ijk >= 0) & (ijk < np.array(S.occ.shape))).all(-1) & (t[:, 1:] - t[:, :-1] > 1e-15)
    occ = np.zeros(mid.shape, bool)
    occ[inb] = S.occ[ijk[inb][:, 0], ijk[inb][:, 1], ijk[inb][:, 2]]
    pad = np.pad(occ, ((0, 0), (1, 1)))
    st = np.argwhere(pad[:, 1:-1] & ~pad[:, :-2]); en = np.argwhere(pad[:, 1:-1] & ~pad[:, 2:])
    if not len(st):
        return np.zeros((0, 2))
    return np.stack([t[st[:, 0], st[:, 1]], t[en[:, 0], en[:, 1] + 1]], 1)


def intervals(body, w, S, stats=None):
    """剛體 body（prep_d_round.Body）沿 w 平移，與形狀 S 相交的 d 開區間 (n,2)。"""
    w = np.asarray(w, float)
    I1, npair = _surface_intervals(body, w, S)
    I2 = _inside_intervals(np.unique(body.V[body.F].reshape(-1, 3), axis=0), w, S)
    if stats is not None:
        stats["pairs"] = stats.get("pairs", 0) + npair
    return np.concatenate([I1, I2])


def union(I):
    """開區間聯集（排序合併；端點相接者合併）→ (m,2)。"""
    I = np.asarray(I, float)
    I = I[I[:, 1] > I[:, 0]] if len(I) else I
    if not len(I):
        return np.zeros((0, 2))
    I = I[np.argsort(I[:, 0], kind="stable")]
    out = [list(I[0])]
    for lo, hi in I[1:]:
        if lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return np.array(out)


def merge_boxes(occ):
    """bool 3D → [(i0,i1,j0,j1,k0,k1)]（半開，體素 index），不重疊、聯集＝occ（V2 對照用；同 grasp_oracle_..._supdiag.merge_boxes）。"""
    runs = {}
    I, J, _ = occ.shape
    for i in range(I):
        for j in range(J):
            col = np.concatenate([[False], occ[i, j], [False]]).astype(np.int8)
            d = np.diff(col); s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
            for a, b in zip(s, e):
                runs.setdefault((i, a, b), []).append(j)
    ys = {}
    for (i, a, b), js in runs.items():
        js = sorted(js); s = js[0]
        for p, q in zip(js, js[1:] + [None]):
            if q != p + 1:
                ys.setdefault((s, p + 1, a, b), []).append(i); s = q
    out = []
    for (j0, j1, a, b), is_ in ys.items():
        is_ = sorted(is_); s = is_[0]
        for p, q in zip(is_, is_[1:] + [None]):
            if q != p + 1:
                out.append((s, p + 1, j0, j1, a, b)); s = q
    return out


def boxes_of(S):
    ax = np.eye(3)
    return [(ax, S.gm + np.array([i0, j0, k0]) * S.vs, S.gm + np.array([i1, j1, k1]) * S.vs) for i0, i1, j0, j1, k0, k1 in merge_boxes(S.occ)]
