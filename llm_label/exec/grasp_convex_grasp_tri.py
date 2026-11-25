#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_convex_grasp_tri.py — ＝grasp_convex_grasp_v3.search，物體障礙物改成 GT 網格三角形（grasp_tri_pairs_v2.blocked）。★ 新檔；v3 不改。
（G-G 新規則，使用者 2026-11-23「算完對的話直接跑gg」；驗證 SPEC_grasp_tri_pairs_verify.md。）
2026-11-23 寫成後、尚未用於任何結果前改：物體用 grasp_tri_pairs_v3、桌子用 grasp_convex_grasp_v4.pair_intervals（「無解」只在推到 d_far 才判）。
差別只在 pair_intervals：
  物體：每個凸塊 × 每個網格 → blocked（碰到表面的區間＋整塊在內的空隙），各段標該物體標籤。
  桌子：仍是軸向方塊＋R_CLEAR，用 v3 的 pair_intervals（同 P-P）。
search 迴圈（條件 2、3、4、跳躍、關卡名、raise 條件）與 v3 一字不差。
"""
import time

import numpy as np
import trimesh

import grasp_convex_grasp_v3 as G3
import grasp_convex_grasp_v4 as G4
import grasp_tri_pairs_v3 as TP2
import prep_d_round as PD

MAX_JUMPS = G3.MAX_JUMPS
clear_from, _pieces_world = G3.clear_from, G3._pieces_world


def pair_intervals(pieces, meshes, boxes, w, d0, d_far):
    """meshes：[(標籤, TriMesh)]；boxes：[(lo, hi, r, 標籤)]（桌子）。回 (I, who, n_pairs〔候選三角形數總和〕, steps, n_graze)。"""
    w = np.asarray(w, float)
    I, who, n, st, ng = [], [], 0, 0, 0
    for i, P in enumerate(pieces):
        for lab, M in meshes:
            r = TP2.blocked(P, M, w, d0, d_far)
            n += r["n_cand"]; st += r["steps"]; ng += r["n_graze"]
            for iv in r["blocked"]:
                I.append(iv); who.append((i, lab))
    if boxes:
        Ib, wb, nb, sb = G4.pair_intervals(pieces, boxes, w, d0, d_far)
        I += [tuple(x) for x in Ib]; who += wb; n += nb; st += sb
    return (np.array(I, float) if I else np.zeros((0, 2))), who, n, st, ng


def search(H, C0, CF, CFA, Ff, c, u, k, d_reach, d_far, close_pieces, other_meshes, table_boxes, tgt_mesh, mesh, hull_obj, sl, Wb0):
    """other_meshes：[(標籤, TriMesh)] 其他／支撐物；table_boxes：[(lo, hi, r, "table")]；tgt_mesh：[(標籤, TriMesh)] 目標。"""
    t0 = time.perf_counter(); w = -np.asarray(u, float)
    I2, who2, n2, s2, g2 = pair_intervals(close_pieces, other_meshes, table_boxes, w, d_reach, d_far)
    d = clear_from(I2, d_reach)
    jumps = []
    by2 = None if not len(I2) else (lambda r_: None if r_[1] is None else who2[r_[1]][1])(PD.min_clear(I2, d_reach))
    base = lambda: dict(by_c2=by2, jumps=jumps, n_pairs_c2=n2, steps_c2=s2, graze_c2=g2, t=time.perf_counter() - t0)
    if d is None or d > d_far:
        return dict(base(), d=None, gate="close_backoff_exceeded", d_c2=None)
    d_c2 = d
    side_of = {L: s for s in (1, -1) for L in sl[s]}
    for _ in range(MAX_JUMPS):
        _, fq, first = CFA._E_G(H, c, w, u, k, d, mesh, hull_obj, sl, C0["relB"], {}, C0)
        if not (np.isfinite(fq[1]) and np.isfinite(fq[-1])):
            return dict(base(), d=d, gate="no_contact_angle", d_c2=d_c2)
        if first is None:
            return dict(base(), d=d, gate=None, fq=[float(fq[1]), float(fq[-1])], d_c2=d_c2)
        L = first[0]
        if L in Ff.STATIC:
            Tl = H.world(np.asarray(c, float), u, k, 0.0)[L] @ H.geoms[L][1]
            m = H.geoms[L][2].copy(); m.apply_transform(Tl)
            pcs = _pieces_world([trimesh.convex.convex_hull(np.asarray(m.vertices, float))], np.eye(4)); why = "static"
        else:
            s = side_of[L]; q = float(fq[s]); nk = max(1, int(np.ceil(q / CFA.SEG_W - 1e-12)))
            pcs = _pieces_world([pm for _, _, pm in CF.swept_pieces(C0["coefB"][L], H.geoms[L][2], q, nk)], Wb0); why = f"nonpad q≤{q:.4f}"
        IL, _, nL, sL, gL = pair_intervals(pcs, tgt_mesh, [], w, d, d_far)
        dL = clear_from(IL, d)
        if dL is not None and dL <= d + 1e-12:
            raise RuntimeError(f"{L} 在 d={d}：_E_G 判碰，凸塊判不碰（凸塊應包住）")
        jumps.append(dict(link=L, why=why, d_from=d, d_to=dL, n_pairs=nL, steps=sL, graze=gL))
        if dL is None or dL > d_far:
            return dict(base(), d=None, gate="nonpad_backoff_exceeded", d_c2=d_c2)
        d = clear_from(I2, dL)
        if d is None or d > d_far:
            return dict(base(), d=None, gate="close_backoff_exceeded", d_c2=d_c2)
    raise RuntimeError(f"跳躍超過 {MAX_JUMPS} 次")
