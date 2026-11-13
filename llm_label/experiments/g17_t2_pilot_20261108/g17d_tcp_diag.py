#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""g17d_tcp_diag.py — 診斷 g17d 篩題第 11 題 stkb3_scene0007 pick(O1) 的「TCP 反覆計算未收斂」：
對 O1 每個候選照 grasp_g17d.tip_depth 求 s，再逐次印 solve_tcp 內部（g z、指墊 z 範圍、寬度 w、合爪角 fc、Δ）。ROS_DOMAIN_ID=59。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "exec"))
import numpy as np
import faithful as F, faithful_v2 as F2, grasp_g17 as G, grasp_gen_v3 as GG3, grasp_oracle_g11 as O11, grasp_g17d as Gd
Gd.patch()  # 第二次跑：套用精確寬度
sc, x = "stkb3_scene0007", 1
sg, me, _ = GG3.load_scene(sc); N = len(sg["nodes"])
on = {(a, b) for a in range(N) for b in range(N) if sg["on"][a][b]}
sg2, m2 = O11.apply(sg, me, {}, on)
print("O1", sg["nodes"][x].get("name"), "z", m2[x].vertices[:, 2].min().round(4), m2[x].vertices[:, 2].max().round(4))
S = F2.Server(); Gr = G.Gripper(S)
try:
    c = np.array(sg2["nodes"][x]["centroid_m"]); mesh = m2[x]; top = float(mesh.vertices[:, 2].max())
    cands, _ = G.GG.candidates(mesh, c)
    for cd in cands:
        if "skipped" in cd: continue
        u, a = cd["u"], cd["a"]; e = G.D.entry_point(mesh.convex_hull, c, u); dc = float((c - e) @ u)
        try:
            s, h = Gd.tip_depth(Gr, mesh, e, u, a, dc); print(cd["axis"], cd["theta"], cd["h_sign"], "OK s", round(s, 4)); continue
        except ValueError as ex:
            print(cd["axis"], cd["theta"], cd["h_sign"], "dc", round(dc, 4), "ERR", ex)
        # 逐次印
        s = dc
        for it in range(4):
            Dl = 0.0
            for j in range(G.TCP_ITER):
                g = e + (s - Dl) * u
                z = Gr.corners(g, u, a, 0.0)[:, 2]
                w, _ = F.grasp_width(mesh, a, float(z.min()), min(float(z.max()), top))
                fc = Gr.fc(w); Dn = Gr.shift(fc, u, a)
                print(f"   tip_it{it} s={s:.4f} tcp_it{j} padz=[{z.min():.4f},{min(z.max(), top):.4f}] w={w:.4f} fc={fc:.4f} Δ={Dn:.4f}")
                if abs(Dn - Dl) < G.TCP_TOL: break
                Dl = Dn
            else:
                break
            s = dc - Gd.tip_offset(Gr, u, a, fc)
        break
finally:
    S.close()
