"""入口點：原始網格 vs 凸包，stkb3_scene0004 各物體各候選的 dc＝(c−e)·u。只印出。"""
import sys, numpy as np
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import grasp_gen as GG, grasp_gen_v3 as GG3
D = GG.D
sg, meshes, names = GG3.load_scene("stkb3_scene0004")
for i, m in meshes.items():
    c = np.array(sg["nodes"][i]["centroid_m"]); cands, _ = GG.candidates(m, c)
    print(f"O{i} {names[i]}  watertight={m.is_watertight}  質心 z={c[2]:.4f} 網格 z [{m.vertices[:,2].min():.4f},{m.vertices[:,2].max():.4f}]  質心在網格內={bool(m.contains([c])[0]) if m.is_watertight else '無法判斷'}")
    for cd in cands:
        if "skipped" in cd: print("   ", cd["axis"], "skipped"); continue
        u = cd["u"]
        try: er = float((c - D.entry_point(m, c, u)) @ u)
        except ValueError as e: er = None
        eh = float((c - D.entry_point(m.convex_hull, c, u)) @ u)
        print(f"    {cd['axis']:5s} θ{cd['theta']:.0f} h{cd['h_sign']:+d}: dc 原始網格 {er if er is None else round(er*1000,1)} mm、凸包 {eh*1000:.1f} mm")
