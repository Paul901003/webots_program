import sys, numpy as np
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F, stage1_poses_ik as S1
G = S1.G
qs = [S1.HOME_DEG, [10, -70, 100, -120, -90, 30], [-25, -100, 80, -60, -80, -45], [40, -60, 120, -150, -100, 90]]
S = F.Server()
try:
    for q in qs:
        T = G.webots_tool_slot_transform_world(list(np.radians(q)))     # IK 用的 toolSlot（世界）
        y, x = T[:3, 1], T[:3, 0]
        tcp_pred = T[:3, 3] + S1.D_TCP * y                   # 目前程式認定的 TCP
        for f in (0.0, 0.3):
            p = S.fk(q, f, [F.PAD_L, F.PAD_R, "tool0"])
            L, R = np.array(p[F.PAD_L][:3]), np.array(p[F.PAD_R][:3])
            mid = (L + R) / 2 + np.array([-0.4, 0, 0])      # MoveIt world = 手臂底座 → 加回 BASE
            d = mid - tcp_pred
            print(f"q={q} finger={f}: 指墊中點−程式TCP = 沿接近軸 {d@y*1000:+.2f} mm, 沿閉合軸 {d@x*1000:+.2f} mm, 其他 {np.linalg.norm(d-(d@y)*y-(d@x)*x)*1000:.2f} mm；"
                  f"兩指墊中心距離/2 = {np.linalg.norm(L-R)/2*1000:.2f} mm；pad_gap(淨寬) = {F.pad_gap(S, q, f)*1000:.2f} mm")
finally:
    S.close()
