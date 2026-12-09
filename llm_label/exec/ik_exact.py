"""ik_exact.py — 只回精確 IK 解（使用者 2026-11-24：「這種一定要有姿態存在的不能是近似解」）。★ 新檔；ik_ur5e_official.py 不改。
＝ik_ur5e_official.ik_all 去掉「沒有精確解且接近可達邊界時退回數值 IK（容許位置 5 mm、角度 2° 的近似解）」那一段：
  解析解（ik_ur5e_official.solve，只含精確解）→ 關節範圍內 → 去重（各關節差 < 1°，同原）→ 依離 q_prev 距離排序（同原）。沒有 → 回空（＝該姿勢不存在）。
  另斷言每個回傳的解 FK 位置誤差 ≤ 1e-6 m、姿態誤差 ≤ 1e-4°（stage1b_cartesian.errs；精確解應為數值誤差等級，不合 raise）。
patch()：C.ik_all（stage1c_moveit，oracle 全部 IK 呼叫都經這個模組屬性：夾取姿勢 grasp_lazy_seq:47、夾取預備點 pp_lazyapproach.path_f2:117、
  放置姿勢 place2:178、放置預備點 place2:194）換成 ik_exact；原本必須是 ik_ur5e_official.ik_all。
緣由：stkb5_scene0264 0112c213 蘋果的夾取預備點（夾取點上方 0.1 m）沒有精確解（精確可達到約 0.098 m），
  原 ik_all 退回數值 IK 給出手臂伸直 q3＝0 的近似解而被接受（RESULT_o4_checks.md §10）。
"""
import numpy as np

import ik_ur5e_official as IKO
import stage1_poses_ik as S1
import stage1b_cartesian as B

EXACT_POS, EXACT_ANG = 1e-6, 1e-4   # 角度用 acos(內積)，在 1 附近浮點雜訊約 1e-6°，所以取 1e-4°
N_CALL, N_EMPTY = [0], [0]


def ik_exact(T_t, q_prev):
    N_CALL[0] += 1
    lo, hi = (np.degrees(v) for v in IKO.G._joint_bounds_rad())
    sols = []
    for q, ex in IKO.solve(T_t):
        if not ex:
            continue
        qd = np.degrees(q)
        if np.any(qd < lo - 1e-9) or np.any(qd > hi + 1e-9):
            continue
        qd = list(map(float, qd))
        pe, ae, ce = B.errs(qd, T_t)
        if pe > EXACT_POS or ae > EXACT_ANG or ce > EXACT_ANG:
            raise RuntimeError(f"解析解誤差過大：位置 {pe} m、角度 {ae}/{ce}°")
        if not any(np.max(np.abs(np.array(qd) - np.array(o))) < 1.0 for o in sols):
            sols.append(qd)
    if not sols:
        N_EMPTY[0] += 1
    return sorted(sols, key=lambda q: float(np.linalg.norm(np.array(q) - np.array(q_prev))))


def patch():
    import stage1c_moveit as C
    if C.ik_all is not IKO.ik_all:
        raise RuntimeError(f"C.ik_all 不是 ik_ur5e_official.ik_all：{C.ik_all}")
    C.ik_all = ik_exact
    if S1.POS_TOL != 0.005:
        raise RuntimeError("POS_TOL 與預期不符")
