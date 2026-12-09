#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gripper_kin.py — 2F-140 合爪運動學（相對 robotiq_140_base_link），讀 oracle 同一份 nodup xacro（grasp_g17f.XACRO）。

規格：llm_label/experiments/task_design_20261115/SPEC_grasp_closedform.md §1 F1（2026-11-20，使用者「好」）。
- T_link(link, q)：link 在 URDF 根座標的位姿；q＝夾爪角（主動關節 finger_joint＝q，其餘依 mimic multiplier/offset）。
- rel(link, q)：相對 robotiq_140_base_link。
- motion_coef(Wb, link, To)：link 碰撞網格世界位姿 = M0 + Mc·cos q + Ms·sin q（F1：轉角／弧角恰＝q），
  由 q=0、π/2、π 解出並在 q=0.35、0.7 驗證（誤差 >1e-12 raise）。
驗證 F1：experiments/task_design_20261115/closedform/verify_f1_finger_kin.py。
"""
import subprocess

import numpy as np
from urdf_parser_py.urdf import URDF

import grasp_g17f as Ff

BASE = "robotiq_140_base_link"
_U = None


def _urdf():
    global _U
    if _U is None:
        cmd = f"source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash && xacro {Ff.XACRO}"
        _U = URDF.from_xml_string(subprocess.run(["bash", "-c", cmd], check=True, capture_output=True, text=True).stdout)
    return _U


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def _axang(a, t):
    a = np.asarray(a, float) / np.linalg.norm(a); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def T_link(link, q):
    u = _urdf(); J = {j.child: j for j in u.joints}; T = np.eye(4)
    while link in J:
        j = J[link]; o = j.origin; A = np.eye(4)
        A[:3, :3] = _rpy(*(o.rpy if o and o.rpy else [0, 0, 0])); A[:3, 3] = o.xyz if o and o.xyz else 0
        if j.type in ("revolute", "continuous"):
            if j.mimic:
                v = q * j.mimic.multiplier + (j.mimic.offset or 0)
            elif j.name.endswith("finger_joint"):
                v = q
            else:
                v = 0.0                                   # 手臂關節：本模組只算夾爪相對底座，手臂角度消去
            R = np.eye(4); R[:3, :3] = _axang(j.axis, v); A = A @ R
        T = A @ T; link = j.parent
    return T


def rel(link, q):
    return np.linalg.inv(T_link(BASE, q)) @ T_link(link, q)


def motion_coef(Wb, link, To):
    W = lambda q: Wb @ rel(link, q) @ To
    T0, T1, T2 = W(0.0), W(np.pi / 2), W(np.pi)
    M0 = (T0 + T2) / 2; Mc = (T0 - T2) / 2; Ms = T1 - M0
    for q in (0.35, 0.7):
        e = np.abs(M0 + Mc * np.cos(q) + Ms * np.sin(q) - W(q)).max()
        if e > 1e-12:
            raise RuntimeError(f"{link} 位姿不是 cos q、sin q 的一次式（誤差 {e}）")
    return M0, Mc, Ms
