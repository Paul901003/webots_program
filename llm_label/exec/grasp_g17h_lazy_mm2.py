#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_g17h_lazy_mm2.py — g17h_lazy 只改一處：同 θ 內的排序面積取到 1 mm²（使用者 2026-11-10「是」）。
原排序鍵 (−area, i, −sign) 比原始浮點數；實測兩個實際等面積的候選（stkb5_scene0262 O2 θ90 short/long，差 6e-14 m²；
stkb6_scene0365 O1，差 ~1e-15）每次跑先後不同 → 選中夾法不同。改為 (−round(area/1e-6), i, −sign)：面積差 < 1 mm² 視為相同，
平手依候選原序 i、再依 sign。其餘（候選、單一候選計算、IK、路徑、θ 由大到小逐組）完全沿用 grasp_g17h_lazy（不改該檔）。
使用：import 後 patch()。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_g17 as G17                        # noqa: E402
import grasp_g17h_lazy as L                    # noqa: E402

AREA_UNIT = 1e-6                               # m²（1 mm²）
_poses_theta = L.poses_theta


def poses_theta_mm2(*args, **kw):
    good, allr = _poses_theta(*args, **kw)
    good.sort(key=lambda r: (-round(r["area"] / AREA_UNIT), r["i"], -r["sign"]))
    return good, allr


def patch():
    L.poses_theta = poses_theta_mm2
    G17.grasp = L.grasp_h_lazy
