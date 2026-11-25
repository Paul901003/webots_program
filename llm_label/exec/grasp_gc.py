#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_gc.py — G 只檢查碰不碰（使用者 2026-11-21「為什麼需要那麼精確？我只需要不碰撞」「是」）。★ 新檔；grasp_closedform_approach.py 不改。
import 本模組即把 grasp_closedform_approach._nonpad_fast 換成 nonpad_collide（G_MODE 仍為 "fast"，_E_G 以模組全域名呼叫）。
G 的目的：每根手指在合爪 0→該側指墊接觸角 f 之間，非指墊不碰 hull。只需「碰／不碰」，不需第一次碰到的角度。
做法：每個非指墊 link，0→f 切 ceil(f/SEG_W) 段凸塊（grasp_closedform.swept_pieces，包住真實掃過空間，最多多 1.20 mm，
  closedform/measure_swept_overapprox.py），fcl 對 hull＋hull 一個頂點在凸塊內（hull 整個被包住）；任一碰 → 該 link 回 (f, None)
  （_E_G 以 q ≤ f 判為先碰；g_first_hit 記的角度＝f，不是真的接觸角）；都不碰 → (inf, None)。不做精確解。
與原 _nonpad_fast 差別：原版凸塊碰到後再精確解第一次接觸角、與 f 比；本版凸塊碰到即判先碰（偏保守：凸塊多出的 ≤1.20 mm 內會誤判為碰）。"""
import sys
from pathlib import Path

import fcl
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_closedform_approach as CFA   # noqa: E402

CF = CFA.CF
_orig = CFA._nonpad_fast


def nonpad_collide(H, Wb, mesh, hull_obj, links, qmax, C0, tm):
    out = {}; nk = max(1, int(np.ceil(qmax / CFA.SEG_W - 1e-12))); X0 = np.asarray(mesh.vertices[:1], float)
    for L in links:
        hitp = False
        for _, _, m in CF.swept_pieces(C0["coefB"][L], H.geoms[L][2], qmax, nk):
            tm["fcl_G"] = tm.get("fcl_G", 0) + 1
            if fcl.collide(CFA._piece_obj(m, Wb), hull_obj, fcl.CollisionRequest(), fcl.CollisionResult()) or CFA._inside(m, Wb, X0)[0]:
                hitp = True; break
        out[L] = (float(qmax), None) if hitp else (np.inf, None)
    tm["G_check"] = "collide"
    return out


CFA._nonpad_fast = nonpad_collide
if CFA._E_G.__globals__["_nonpad_fast"] is not nonpad_collide or CFA.G_MODE != "fast":
    raise RuntimeError("替換失敗")
