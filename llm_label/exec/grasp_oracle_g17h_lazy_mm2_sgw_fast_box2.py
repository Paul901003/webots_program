#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17h_lazy_mm2_sgw_fast_box2.py — 同 grasp_oracle_g17h_lazy_mm2_sgw_fast_box（方塊＋3 cm 規格全部相同），
只改夾取預備點距離（使用者 2026-11-14 確認）。原檔不改。
問題（已驗證，scratchpad diag_fail3.py）：預備點固定退 APPROACH_D＝10 cm，但 RRT 段目標物放大 3 cm；夾得深時預備點的指墊離目標物 < 3 cm
  → RRT 終點無效（stkb3_scene0015/0020/0023#0 全部候選皆「指墊↔放大目標物」）。
規則：預備點＝夾取點沿 −u 退 d，
  d = max(APPROACH_D, (top + PAD − zmin) / cosθ + EPS)
  top＝MoveIt 中目標物原尺寸方塊頂（faithful_v4_box 的 S.box，z 範圍＝網格 z 範圍）；PAD＝0.03（同 faithful_v4_box）；
  zmin＝夾取姿態、finger=0 時夾爪最低點：HandMesh（grasp_g17f.HAND：夾爪非指墊 link＋wrist_3＋camera 的碰撞網格頂點）
        ∪ 兩片指墊方塊 8 角點（Gripper.corners；URDF 指墊碰撞體即 box 0.03×0.07×0.0075）；
  cosθ＝−u_z（接近方向與垂直向下的夾角）。
  依據：夾爪最低點高於 top＋PAD ⇒ 夾爪整支在放大目標物方塊之上 ⇒ 不碰放大目標物；支撐物在目標物下方，一併避開（充分條件，斜接近時偏保守）。
  EPS＝1 mm 為數值餘量（我訂的，無依據）。cosθ < 1e-6 → raise（不該出現）。
其餘（IK、RRT、下探、抬起回到預備點）照 grasp_g17f.path_f；抬起終點＝預備點，夾著的物體底部至少高支撐物頂 d·cosθ ≥ 10 cm·cos45°。
記錄：path_f 每次回傳加 prep_d、prep_d_req、cos_theta、zmin、top；chosen["prep"] 改為實際使用的預備點（原 g17h_lazy 記的是 10 cm 版）。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_g17h_lazy_mm2_sgw_fast_box as OB  # noqa: E402  (import 即套用 box 版全部替換)
import faithful_v4_box as F4                           # noqa: E402
import grasp_g17 as G17                                # noqa: E402
import grasp_g17f as Ff                                # noqa: E402
import grasp_g17h_lazy as GL                           # noqa: E402
import grasp_oracle_g17c as O17c                       # noqa: E402
import stage1b_cartesian as B                          # noqa: E402

if GL.Ff is not Ff or GL.B is not B:
    raise RuntimeError("grasp_g17h_lazy 的 Ff/B 不是同一模組")
EPS = 1e-3
_path_f0, _grasp_b = Ff.path_f, G17.grasp


def prep_d(S, oid, g, u, k):
    H = S._hand
    cos = float(-u[2])
    if cos < 1e-6:
        raise RuntimeError(f"接近方向非向下：u={u.tolist()}")
    V, _, _ = H.hm.world(g, u, k, 0.0)
    zmin = float(min(V[:, 2].min(), H.Gr.corners(g, u, k, 0.0)[:, 2].min()))
    c, R, sz = S.box[oid]
    if abs(R[2, 2] - 1.0) > 1e-9:
        raise RuntimeError(f"{oid} 方塊非直立：R={R.tolist()}")
    top = float(c[2] + sz[2] / 2)
    req = (top + F4.PAD - zmin) / cos + EPS
    return max(B.APPROACH_D, req), dict(prep_d_req=req, cos_theta=cos, zmin=zmin, top=top)


def path_f2(S, x, oid, g, p_pre, u, k, e, q_g, q0, fc, supports, objs_all, T):
    if not np.allclose(p_pre, g - B.APPROACH_D * u, atol=1e-12):
        raise RuntimeError("p_pre 不是原規則 g − APPROACH_D·u")
    d, info = prep_d(S, oid, g, u, k)
    p2 = g - d * u
    ok, rec = _path_f0(S, x, oid, g, p2, u, k, e, q_g, q0, fc, supports, objs_all, T)
    rec.update(info, prep_d=d)
    if ok:
        S._last_prep = p2.tolist()
    return ok, rec


def grasp_box2(S, Gr, x, *a, **k):
    S._hand = Ff.hand(S, Gr); S._hand.Gr = Gr; S._last_prep = None
    r = _grasp_b(S, Gr, x, *a, **k)
    if r["chosen"] is not None:
        if S._last_prep is None:
            raise RuntimeError("有 chosen 但沒有成功的 path_f2")
        r["chosen"]["prep"] = S._last_prep
    return r


Ff.path_f, G17.grasp = path_f2, grasp_box2

if __name__ == "__main__":
    O17c.main()
