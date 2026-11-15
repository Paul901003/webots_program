#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""ik_ur5e_official.py — 同 ik_ur5e_webots.py（解析 IK 推導、輸出規則、退回數值 IK 全部相同），只把連桿尺寸換成 Universal Robots 官方 UR5e DH
（https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/ ，
2026-11-15 讀取：d1 0.1625、a2 0.425、a3 0.3922、d4 0.1333、d5 0.0997、d6 0.0996；與 MoveIt URDF ur_description 相同）。
使用者 2026-11-15「好」：Webots UR5e.proto（＝官方 Cyberbotics R2025a）尺寸四捨五入到 1 mm（0.163/0.392/0.134/0.100/0.100）是錯的；
只改 IK 用的公式（Webots 手臂不動，主線拍攝不受影響）。也提供 tool_slot_official(joints_rad)：同 generate_candidate_viewpoints.
webots_tool_slot_transform_world 的鏈結構，尺寸換官方值（y 向偏移 0.138−0.1317＋0.127＝0.1333）；呼叫端（oracle）用它替換 G 的函式，
使數值 IK（退回用）、stage1b_cartesian.errs、Gripper 標定 X 全部用同一套官方尺寸。⚠ 題目設計不夠嚴謹，暫時驗證。
以下為原說明：
ik_ur5e_webots.py — Webots UR5e toolSlot 連桿鏈的解析 IK（使用者 2026-11-11「b」「開始」：檢查加速規格 B 第一項）。
取代 stage1c_moveit.ik_all（scipy least_squares 16 種子、數值 Jacobian；檢查時間 40%）。既有檔案不改；由 *_fast oracle 替換 C.ik_all。

連桿鏈＝generate_candidate_viewpoints.webots_tool_slot_transform_world（T＝Trans(t)·Rot）：
  Base(ROBOT_BASE_M) · Tz0.163 Rz(q1) · Ty0.138 Ry(q2) · Ry(π/2) · T(0,−0.131,0.425) Ry(q3) · Tz0.392 Ry(q4) · Ry(π/2) · Ty0.127 Rz(q5)
  · Tz0.100 Ry(q6) · Ty0.100（toolSlot）
推導（A＝肩座標：base 上移 0.163 再繞 z 轉 q1；θ2＝q2＋π/2，θ23＝θ2＋q3，φ＝θ23＋q4＋π/2）：
  q2..q4 都繞 y_A，y_A 方向偏移恆為 0.138−0.131＋0.127＝0.134；tool＝O6＋0.1·y6，y6＝q6 軸＝目標 y 軸 → O6＝p−0.1·Y_t 已知；
  O6 在 q5 軸上（O6＝O5＋0.1·Z5，Z5⊥y_A）→ O6·y_A＝0.134 → q1（2 解）；
  y6 在 A 中＝(−s5 cφ, c5, s5 sφ) → c5＝Y_t·y_A → q5＝±acos（2 解）；
  R_A＝Rz(−q1)R＝Ry(φ)Rz(q5)Ry(q6) → φ＝atan2(R_A[2,1]/s5, −R_A[0,1]/s5)、q6＝atan2(R_A[1,2]/s5, R_A[1,0]/s5)；
  O5＝O6−0.1·Z5，(X,Z)＝0.425(sθ2,cθ2)＋0.392(sθ23,cθ23) → 平面 2R（q3＝±acos，2 解）；q4＝φ−θ23−π/2。共最多 8 解。
  |s5|<1e-9（腕奇異）不產生解（記入 SINGULAR 計數）。
輸出規則同 ik_all＋grasp_oracle_g17b.ik_all_fixed：角度包到 (−180,180]，只留關節範圍內（JOINT_LIMITS_DEG）、
  且 stage1b_cartesian.errs 通過 POS_TOL/ANG_TOL 者；1° 內去重；依與 q_prev（原值，度）的歐氏距離排序。單位：輸入 T_t（世界 4×4，m）、q_prev 度；輸出度。
解析解為空時退回原數值 IK（見 ik_all）。驗證：llm_label/experiments/sayplan_nl_20261111/check_ik_fast.py。
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1c_moveit as C                     # noqa: E402
import stage1_poses_ik as S1                   # noqa: E402
import stage1b_cartesian as B                  # noqa: E402

G = C.G
D1, Y2, Y3, A2, A3, Y5, D5, D6 = 0.1625, 0.138, -0.1317, 0.425, 0.3922, 0.127, 0.0997, 0.0996   # 官方 UR5e DH（YOFF＝d4＝0.1333）


def tool_slot_official(joints_rad):
    """G.webots_tool_slot_transform_world 的同一鏈結構，尺寸＝官方 UR5e DH。"""
    q = joints_rad; ft, ar = G._fixed_transform, G._axis_angle_rotation
    T = ft(G.ROBOT_BASE_M)
    T = T @ ft([0.0, 0.0, D1], ar([0, 0, 1], q[0]))
    T = T @ ft([0.0, Y2, 0.0], ar([0, 1, 0], q[1]))
    T = T @ ft([0.0, 0.0, 0.0], ar([0, 1, 0], math.pi / 2))
    T = T @ ft([0.0, Y3, A2], ar([0, 1, 0], q[2]))
    T = T @ ft([0.0, 0.0, A3], ar([0, 1, 0], q[3]))
    T = T @ ft([0.0, 0.0, 0.0], ar([0, 1, 0], math.pi / 2))
    T = T @ ft([0.0, Y5, 0.0], ar([0, 0, 1], q[4]))
    T = T @ ft([0.0, 0.0, D5], ar([0, 1, 0], q[5]))
    return T @ ft([0.0, D6, 0.0])
YOFF = Y2 + Y3 + Y5
SINGULAR = [0]


def _wrap(a):
    a = math.fmod(a + math.pi, 2 * math.pi)
    if a <= 0:
        a += 2 * math.pi
    return a - math.pi


NEAR_DC, NEAR_LIM_DEG = 1.05, 3.0
LAST = {}


def solve(T_t):
    """回傳 [(解（弧度、未過濾關節範圍）, 是否精確)]；超出可達的邊界解標 False。"""
    base = np.asarray(G.ROBOT_BASE_M, float)
    p = np.asarray(T_t[:3, 3], float) - base - np.array([0.0, 0.0, D1])
    R = np.asarray(T_t[:3, :3], float)
    Yt = R[:, 1]
    O6 = p - D6 * Yt
    r = math.hypot(O6[0], O6[1])
    if r < abs(YOFF) - 1e-12:
        return []
    psi = math.atan2(O6[1], O6[0]); asn = math.asin(max(-1.0, min(1.0, YOFF / r)))
    out = []
    LAST["near_reach"] = False
    for q1 in (psi - asn, psi - math.pi + asn):
        c1, s1 = math.cos(q1), math.sin(q1)
        yA = np.array([-s1, c1, 0.0])
        c5 = float(np.clip(Yt @ yA, -1.0, 1.0))
        RzT = np.array([[c1, s1, 0.0], [-s1, c1, 0.0], [0.0, 0.0, 1.0]])
        RA = RzT @ R
        O6A = RzT @ O6
        for q5 in (math.acos(c5), -math.acos(c5)):
            s5 = math.sin(q5)
            if abs(s5) < 1e-9:
                SINGULAR[0] += 1; continue
            phi = math.atan2(RA[2, 1] / s5, -RA[0, 1] / s5)
            q6 = math.atan2(RA[1, 2] / s5, RA[1, 0] / s5)
            X = O6A[0] - D5 * math.sin(phi); Z = O6A[2] - D5 * math.cos(phi)
            Dc = (X * X + Z * Z - A2 * A2 - A3 * A3) / (2 * A2 * A3)
            if abs(Dc) > 1.0:                  # 超出可達：無精確解（近似解交給 ik_all 退回數值 IK，見 ik_all 說明）
                if abs(Dc) <= NEAR_DC:
                    LAST["near_reach"] = True
                continue
            exact = True
            for q3 in (math.acos(Dc), -math.acos(Dc)):
                th2 = math.atan2(X, Z) - math.atan2(A3 * math.sin(q3), A2 + A3 * math.cos(q3))
                q2 = th2 - math.pi / 2
                q4 = phi - th2 - q3 - math.pi / 2
                out.append(([_wrap(v) for v in (q1, q2, q3, q4, q5, q6)], exact))
    return out


FALLBACK = [0]


def ik_all(T_t, q_prev):
    """解析解（精確解、關節範圍內、通過 errs 容許誤差）；一個都沒有、且目標接近可達邊界時退回原數值 IK（grasp_oracle_g17b.ik_all_fixed 包的
    stage1c_moveit.ik_all）。原因（2026-11-11 驗證 2）：原數值 IK 在目標稍微超出可達範圍時，會回傳落在容許誤差內（5 mm、2°）的
    最小平方折衷解（例 q3=0 手臂伸直），此解無公式可重現；退回數值 IK 使這些情況結果與原本完全相同。FALLBACK 記退回次數。
    「接近邊界」＝某分支 1<|Dc|≤NEAR_DC（約超出可達 5% 內），或精確解超出關節範圍 ≤ NEAR_LIM_DEG；其餘無解情況直接回傳空
    （遠超出可達時數值 IK 同樣無解；以 check_ik_fast 驗證 2 確認）。"""
    lo, hi = (np.degrees(v) for v in G._joint_bounds_rad())
    sols = []; near_lim = False
    for q, _ in solve(T_t):
        qd = np.degrees(q)
        if np.any(qd < lo - 1e-9) or np.any(qd > hi + 1e-9):
            if np.all(qd >= lo - NEAR_LIM_DEG) and np.all(qd <= hi + NEAR_LIM_DEG):
                near_lim = True
            continue
        qd = list(map(float, qd))
        pe, ae, ce = B.errs(qd, T_t)
        if pe <= S1.POS_TOL and ae <= S1.ANG_TOL and ce <= S1.ANG_TOL:
            if not any(np.max(np.abs(np.array(qd) - np.array(o))) < 1.0 for o in sols):
                sols.append(qd)
    if not sols and (LAST["near_reach"] or near_lim):
        import grasp_oracle_g17b as O17b       # 延後 import（該模組 import 時會設定 C.ik_all；_ik_all0 為原數值 IK）
        FALLBACK[0] += 1
        return O17b.ik_all_fixed(T_t, q_prev)
    return sorted(sols, key=lambda q: float(np.linalg.norm(np.array(q) - np.array(q_prev))))
