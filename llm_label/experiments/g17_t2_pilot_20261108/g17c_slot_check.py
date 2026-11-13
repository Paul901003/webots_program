#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""g17c_slot_check.py — 桌面放置區 6 格的手臂可達驗證（使用者 2026-11-08 確認規格：工作空間外、手臂可達的放置區）。
每格 (x, y)：TCP 由上往下（u = (0,0,-1)），閉合軸 yaw ∈ {0, 45, 90, 135}°，TCP 高度 z ∈ {0.03, 0.10, 0.20} m（放下點／預備點量級）。
各組合：C.ik_all（Webots 關節範圍，種子 HOME）→ 有解者取第一個做 MoveIt 碰撞檢查（空場景，只有手臂＋桌；finger 0）。
只是預先篩格子；實際放置時仍做完整放置運動檢查（帶物體、照實際夾取姿態）。ROS_DOMAIN_ID=59。
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "exec"))
import faithful_v2 as F2
import grasp_g17 as G17
C, S1 = G17.C, G17.S1
SLOTS = {"L1": (-0.15, 0.55), "L2": (0.00, 0.55), "L3": (0.15, 0.55), "R1": (-0.15, -0.55), "R2": (0.00, -0.55), "R3": (0.15, -0.55)}
S = F2.Server()
try:
    S.clear()
    home = list(map(float, S1.HOME_DEG))
    for name, (x, y) in SLOTS.items():
        row = []
        for z in (0.03, 0.10, 0.20):
            ok = 0
            for yaw in (0, 45, 90, 135):
                a = np.radians(yaw)
                sols = C.ik_all(S1.tcp_frame(np.array([x, y, z]), np.array([0, 0, -1.0]), np.array([np.cos(a), np.sin(a), 0])), home)
                if sols and S.check([dict(q=sols[0], finger=0.0)])[0]["valid"]:
                    ok += 1
            row.append(f"z={z:.2f}:{ok}/4")
        print(name, (x, y), f"離底座 {np.hypot(x + 0.4, y):.2f} m", " ".join(row), flush=True)
finally:
    S.close()
