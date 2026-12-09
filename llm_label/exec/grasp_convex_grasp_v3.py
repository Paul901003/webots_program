#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_convex_grasp_v3.py — ＝grasp_convex_grasp_v2.py，唯一差別：用 grasp_convex_pairs_v3（實心判相交＋網格精確距離）。★ 新檔（2026-11-22，使用者「好」）。
v2：＝grasp_convex_grasp.py，唯一差別：用 grasp_convex_pairs_v2（凸塊實心）。★ 新檔（2026-11-22，使用者「好」）。
原說明：SPEC_grasp_convex_c4.md §2（使用者 2026-11-22「好」）。★ 新檔。
條件 2＋3＋4 的夾取深度：自伸入極限起，碰撞時只跳到「該碰撞剛好結束」處（凸塊配對區間，grasp_convex_pairs 的單對推進），不逐格、不二分。
pair_intervals(pieces, boxes, w, d0, d_far)：每對凸塊×凸障礙物的 [lo, hi]（同 grasp_convex_pairs.first_clear 的每對算法），回 (I, who, n_pairs, steps)。
search(...)：§2 迴圈，回 dict(d, gate, jumps, ...)。
"""
import time

import numpy as np
import trimesh

import grasp_convex_pairs_v3 as CP
import prep_d_round as PD

MAX_JUMPS = 1000


def pair_intervals(pieces, boxes, w, d0, d_far):
    w = np.asarray(w, float)
    I, who, n, st = [], [], 0, 0
    obs = [(CP._box_obj(lo, hi), np.asarray(lo, float) - r, np.asarray(hi, float) + r, r, lab) for lo, hi, r, lab in boxes]
    for i, P in enumerate(pieces):
        for ob, blo, bhi, r, lab in obs:
            a_lo, a_hi = CP._aabb_range(P, blo, bhi, w)
            if a_lo > a_hi or a_hi < d0 or a_lo > d_far:
                continue
            n += 1
            ds = min(d_far, a_hi + CP.PAD)
            if CP._dist(P, ob, r, ds, w) <= CP.TOL:
                hi = np.inf
            else:
                hi, k = CP._advance(P, ob, r, ds, w, -1, a_lo - CP.PAD); st += k
                if hi is None:
                    continue
            lo, k = CP._advance(P, ob, r, a_lo - CP.PAD, w, +1, a_hi + CP.PAD); st += k
            if lo is None:
                raise RuntimeError(f"凸塊 {i}↔{lab}：往內有接觸但往外推不到接觸")
            I.append((lo, hi)); who.append((i, lab))
    return (np.array(I) if I else np.zeros((0, 2))), who, n, st


def clear_from(I, d):
    """不在 I 任何開區間內、≥ d 的最小值（None＝無限遠）。"""
    if not len(I):
        return float(d)
    return PD.min_clear(I, d)[0]


def _pieces_world(meshes, T):
    out = []
    for m in meshes:
        V = (np.c_[np.asarray(m.vertices, float), np.ones(len(m.vertices))] @ T.T)[:, :3]
        out.append(CP.Piece(V, np.asarray(m.faces, int)))
    return out


def search(H, C0, CF, CFA, Ff, c, u, k, d_reach, d_far, close_pieces, other_boxes, tgt_boxes, mesh, hull_obj, sl, Wb0):
    """close_pieces：合爪 70 凸塊（世界，d＝0）；other_boxes：其他／支撐方塊＋桌；tgt_boxes：目標方塊。"""
    t0 = time.perf_counter(); w = -np.asarray(u, float)
    I2, who2, n2, s2 = pair_intervals(close_pieces, other_boxes, w, d_reach, d_far)
    d = clear_from(I2, d_reach)
    jumps = []
    # 2026-11-22 加（SPEC_grasp_convex_integrate.md，只多回傳欄位、算法不變）：條件 2 第一個不碰處與擋住者（物體標籤）
    by2 = None if not len(I2) else (lambda r_: None if r_[1] is None else who2[r_[1]][1])(PD.min_clear(I2, d_reach))
    if d is None or d > d_far:
        return dict(d=None, gate="close_backoff_exceeded", d_c2=None, by_c2=by2, jumps=jumps, n_pairs_c2=n2, steps_c2=s2, t=time.perf_counter() - t0)
    d_c2 = d
    side_of = {L: s for s in (1, -1) for L in sl[s]}
    for _ in range(MAX_JUMPS):
        _, fq, first = CFA._E_G(H, c, w, u, k, d, mesh, hull_obj, sl, C0["relB"], {}, C0)
        if not (np.isfinite(fq[1]) and np.isfinite(fq[-1])):
            return dict(d=d, gate="no_contact_angle", d_c2=d_c2, by_c2=by2, jumps=jumps, n_pairs_c2=n2, steps_c2=s2, t=time.perf_counter() - t0)
        if first is None:
            return dict(d=d, gate=None, fq=[float(fq[1]), float(fq[-1])], d_c2=d_c2, by_c2=by2, jumps=jumps, n_pairs_c2=n2, steps_c2=s2, t=time.perf_counter() - t0)
        L = first[0]
        if L in Ff.STATIC:
            Tl = H.world(np.asarray(c, float), u, k, 0.0)[L] @ H.geoms[L][1]
            m = H.geoms[L][2].copy(); m.apply_transform(Tl)
            pcs = _pieces_world([trimesh.convex.convex_hull(np.asarray(m.vertices, float))], np.eye(4)); why = "static"
        else:
            s = side_of[L]; q = float(fq[s]); nk = max(1, int(np.ceil(q / CFA.SEG_W - 1e-12)))
            pcs = _pieces_world([pm for _, _, pm in CF.swept_pieces(C0["coefB"][L], H.geoms[L][2], q, nk)], Wb0); why = f"nonpad q≤{q:.4f}"
        IL, _, nL, sL = pair_intervals(pcs, tgt_boxes, w, d, d_far)
        dL = clear_from(IL, d)
        if dL is not None and dL <= d + 1e-12:
            raise RuntimeError(f"{L} 在 d={d}：_E_G 判碰，凸塊判不碰（凸塊應包住）")
        jumps.append(dict(link=L, why=why, d_from=d, d_to=dL, n_pairs=nL, steps=sL))
        if dL is None or dL > d_far:
            return dict(d=None, gate="nonpad_backoff_exceeded", d_c2=d_c2, by_c2=by2, jumps=jumps, n_pairs_c2=n2, steps_c2=s2, t=time.perf_counter() - t0)
        d = clear_from(I2, dL)
        if d is None or d > d_far:
            return dict(d=None, gate="close_backoff_exceeded", d_c2=d_c2, by_c2=by2, jumps=jumps, n_pairs_c2=n2, steps_c2=s2, t=time.perf_counter() - t0)
    raise RuntimeError(f"跳躍超過 {MAX_JUMPS} 次")
