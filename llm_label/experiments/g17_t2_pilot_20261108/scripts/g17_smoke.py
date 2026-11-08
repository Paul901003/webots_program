"""grasp_g17 煙霧測試：標定、Δ(fc)、stkb3_scene0004 pick(O1)→place(O1,table)→pick(O0)。只印出。"""
import sys, json, time, numpy as np
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F, faithful_v2 as F2, grasp_g17 as G, grasp_gen_v3 as GG3, grasp_oracle_g11 as O11, grasp_oracle_g12 as O12
S = F2.Server()
try:
    Gr = G.Gripper(S)
    print("X toolSlot→tool0 平移", np.round(Gr.X[:3, 3], 5), "標定最大差", f"{Gr.spread:.2e}")
    for f in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        P = Gr.pads_world(np.zeros(3), np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), f)
        gap = abs((P[1][:3, 3] - P[0][:3, 3]) @ P[0][:3, 2]) - F.PAD_T
        print(f"finger {f:.1f}: 前移 Δ {Gr.shift(f)*1000:6.2f} mm、淨寬 {gap*1000:6.2f} mm")
    sg, meshes, _ = GG3.load_scene("stkb3_scene0004")
    objs = {i: F.obj_msg(f"O{i}", meshes[i], G.C.BASE) for i in meshes}
    q = list(G.S1.HOME_DEG); t = time.time()
    r = G.grasp(S, Gr, 1, [0, 1, 2], sg, meshes, objs, q)
    ch = r["chosen"]
    print(f"pick(O1) graspable={r['graspable']} {time.time()-t:.1f}s", {k: ch[k] for k in ("axis", "theta", "h_sign", "depth", "depth_centroid", "depth_fk", "delta", "close_finger")} if ch else r["summary"])
    if ch:
        print("  深度嘗試", [c.get("depths_tried") for c in r["candidates"] if "depths_tried" in c][:3])
        sg2, m2 = O11.apply(sg, meshes, {}, {(a, b) for a in range(3) for b in range(3) if sg["on"][a][b]})
        dd, dmin = O12.spot_far(m2, 1, [0, 1, 2], sg2["nodes"][1]["centroid_m"]); dd = list(np.array(dd) + [0, 0, G.PLACE_OFFSET])
        t = time.time()
        p = G.place(S, 1, [0, 1, 2], m2, objs, ch["q_end"], ch, dd)
        print(f"place(O1,table) ok={p['ok']} gate={p['gate']} {time.time()-t:.1f}s placed_err={p.get('placed_err')} attempts={p['attempts']} dd={p['dd']}")
        if p["ok"]:
            on = {(a, b) for a in range(3) for b in range(3) if sg["on"][a][b] and a != 1}
            sg3, m3 = O11.apply(sg, meshes, {1: p["dd"]}, on)
            objs3 = {i: F.obj_msg(f"O{i}", m3[i], G.C.BASE) for i in m3}
            t = time.time()
            r0 = G.grasp(S, Gr, 0, [0, 1, 2], sg3, m3, objs3, p["q_end"])
            c0 = r0["chosen"]
            print(f"pick(O0) graspable={r0['graspable']} {time.time()-t:.1f}s", {k: c0[k] for k in ("axis", "theta", "h_sign", "depth", "depth_centroid", "depth_fk", "delta")} if c0 else r0["summary"])
            for c in r0["candidates"][:4]:
                print("   候選", c.get("axis"), c.get("theta"), c.get("h_sign"), c.get("gate"), c.get("depths_tried"))
finally:
    S.clear(); S.close()
