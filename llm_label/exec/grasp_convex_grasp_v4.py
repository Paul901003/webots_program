#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_convex_grasp_v4.py — ＝grasp_convex_grasp_v3.py，唯一差別：pair_intervals 的「無解」標記只在推到 d_far 時才打（使用者 2026-11-23「是」）。★ 新檔；v3 不改。
v3 錯（同 grasp_tri_pairs_v2，004_sugar_box q12 實測）：起點 ds＝min(d_far, 外框重疊上界＋1 mm) 距離 ≤ TOL 就記 hi＝inf（無解）；
  ds < d_far 時外框沿 w 已分開、不可能相交，斜向 w 下距離仍可 ≤ TOL → 誤判無解（偏保守：候選被誤淘汰或抓淺）。
改：ds < d_far 且距離 ≤ TOL → hi＝ds；ds＝d_far → hi＝inf（同原）。
另：往外推不到接觸（擦邊）時，hi 處實心不相交 → 記單點 [hi, hi]（同 grasp_tri_pairs_v2）；相交仍 raise。
search 迴圈與 v3 一字不差（以本檔 pair_intervals 取代）。
"""
import numpy as np

import grasp_convex_grasp_v3 as G3
import grasp_convex_pairs_v3 as CP

clear_from, _pieces_world, MAX_JUMPS = G3.clear_from, G3._pieces_world, G3.MAX_JUMPS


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
                hi = np.inf if ds >= d_far else ds
            else:
                hi, k = CP._advance(P, ob, r, ds, w, -1, a_lo - CP.PAD); st += k
                if hi is None:
                    continue
            lo, k = CP._advance(P, ob, r, a_lo - CP.PAD, w, +1, a_hi + CP.PAD); st += k
            if lo is None:      # 擦邊（同 grasp_tri_pairs_v2）：hi 處實心不相交 → 單點；相交仍 raise
                if not np.isfinite(hi) or CP._dist(P, ob, r, hi, w) < 0:
                    raise RuntimeError(f"凸塊 {i}↔{lab}：往內有接觸但往外推不到接觸")
                lo = hi
            I.append((lo, hi)); who.append((i, lab))
    return (np.array(I) if I else np.zeros((0, 2))), who, n, st


def search(*a, **k):
    """＝v3.search，pair_intervals 換成本檔版本（呼叫期間暫換 G3.pair_intervals，結束換回）。"""
    old = G3.pair_intervals
    G3.pair_intervals = pair_intervals
    try:
        return G3.search(*a, **k)
    finally:
        G3.pair_intervals = old
