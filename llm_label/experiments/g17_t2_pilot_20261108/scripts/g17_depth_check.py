"""深度單項驗證：stkb3 前幾場、每物體第一個（未略過的）候選、第一個深度 s=|c−e|、不上抬：
solve_tcp → IK（從 HOME）→ MoveIt FK 合爪 fc 時指墊中點沿 u 的深度，與目標 s 比較；並看質心是否在合爪指墊沿 u 的範圍內（±PAD_HALF）。只印出。"""
import sys, numpy as np
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful_v2 as F2, grasp_g17 as G, grasp_gen as GG, grasp_gen_v3 as GG3
S = F2.Server(); rows = []
try:
    Gr = G.Gripper(S)
    for sc in ["stkb3_scene0001", "stkb3_scene0002", "stkb3_scene0003", "stkb3_scene0004", "stkb3_scene0005"]:
        sg, meshes, names = GG3.load_scene(sc)
        for i, m in meshes.items():
            if len(rows) >= 10: break
            c = np.array(sg["nodes"][i]["centroid_m"]); cands, _ = GG.candidates(m, c)
            cd = next((x for x in cands if "skipped" not in x), None)
            if cd is None: rows.append((sc, i, names[i], "兩軸都太寬", None)); continue
            u, a = cd["u"], cd["a"]; e = G.D.entry_point(m.convex_hull, c, u); s = float((c - e) @ u)
            try:
                g, fc, w, Dl = G.solve_tcp(Gr, m, e, u, a, s, 0.0)
            except RuntimeError as ex:
                rows.append((sc, i, names[i], f"寬度/合爪角求不到：{ex}", None)); continue
            qs = G.C.ik_all(G.S1.tcp_frame(g, u, a), G.S1.HOME_DEG) or G.C.ik_all(G.S1.tcp_frame(g, u, -a), G.S1.HOME_DEG)
            if not qs: rows.append((sc, i, names[i], f"θ{cd['theta']:.0f} 無 IK", None)); continue
            d_fk = G.pad_depth(S, qs[0], fc, e, u)
            rows.append((sc, i, names[i], f"θ{cd['theta']:.0f} {cd['axis']} 寬 {w*1000:.1f} mm fc {fc:.3f} 前移Δ {Dl*1000:.1f} mm",
                         (s * 1000, d_fk * 1000, (d_fk - s) * 1000, abs(d_fk - s) <= GG.PAD_HALF)))
        if len(rows) >= 10: break
finally:
    S.clear(); S.close()
print("| 場景 | 物體 | 候選 | 目標深度 s (mm) | FK 指墊中點深度 (mm) | 差 (mm) | 質心在指墊範圍內 |")
for sc, i, nm, info, v in rows:
    print(f"| {sc} | O{i} {nm} | {info} | " + (" | ".join(["—"] * 4) if v is None else f"{v[0]:.1f} | {v[1]:.1f} | {v[2]:+.2f} | {'是' if v[3] else '否'}") + " |")
