#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""g17d_tip_check.py — 驗 g17d 深度規則：stkb3_scene0005 杯子 O1（疊在 O0 上）夾取後，合爪指墊頂端沿 u 是否＝質心，
並印指墊最低 z vs 杯底 z，再試放到放置區 L1。用法：ROS_DOMAIN_ID=59 本檔"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "exec"))
import numpy as np
import faithful as F, faithful_v2 as F2, grasp_g17 as G, grasp_gen_v3 as GG3, grasp_oracle_g11 as O11
import grasp_oracle_g17d  # noqa: F401  （套用 g17d 深度＋IK 種子修正）
import grasp_oracle_g17c as O
sc, x = "stkb3_scene0005", 1
sg, me, _ = GG3.load_scene(sc); N = len(sg["nodes"])
on = {(a, b) for a in range(N) for b in range(N) if sg["on"][a][b]}
sg2, m2 = O11.apply(sg, me, {}, on); objs = {i: F.obj_msg(f"O{i}", m2[i], G.C.BASE) for i in m2}
S = F2.Server(); Gr = G.Gripper(S)
try:
    r = G.grasp(S, Gr, x, list(range(N)), sg2, m2, objs, list(map(float, G.S1.HOME_DEG))); ch = r["chosen"]
    print("graspable", r["graspable"])
    cand = next(c for c in r["candidates"] if c.get("ok"))
    print("axis", ch["axis"], "theta", ch["theta"], "depth", round(ch["depth"], 4), "depth_centroid", round(ch["depth_centroid"], 4),
          "tip_offset", round(cand["tip_offset"], 4), "delta", ch["delta"], "fc", round(ch["close_finger"], 4))
    g, u, k, fc = (np.array(ch[n]) for n in ("grasp_point", "u", "k")), None, None, ch["close_finger"]
    g, u, k = (np.array(ch[n]) for n in ("grasp_point", "u", "k"))
    cz = Gr.corners(g, u, k, fc); c = np.asarray(sg2["nodes"][x]["centroid_m"])
    print("tip 沿u 超過質心(m)", round(float((cz @ u).max() - c @ u), 4), "(上抬 delta 會讓頂端退回 delta·|u_z|)")
    print("指墊最低z", round(float(cz[:, 2].min()), 4), "杯底z", round(float(m2[x].vertices[:, 2].min()), 4), "質心z", round(float(c[2]), 4))
    grip = {n: ch[n] for n in ("grasp_point", "prep", "u", "k", "close_finger", "q_grasp")}
    p = O.place_slot(S, x, list(range(N)), sg2, m2, objs, {}, ch["q_end"], grip)
    print("place→table ok", p["ok"], "slot", p.get("slot"), "tried", p["slots_tried"])
finally:
    S.close()
