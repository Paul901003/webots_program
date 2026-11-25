#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17c.py — g17c oracle（使用者 2026-11-08：先找一塊工作空間外、手臂可達的區域作為放置物體的地方）。
grasp_oracle_g17.py / g17b.py 不改。與 g17 的差別只在 place(X, "table")：

  放置區 SLOTS：工作空間圓（球心 (0.35,0)、半徑 0.35，物體擺放區）左右兩側各 3 格（下表），離底座 0.60–0.78 m（UR5e 原廠工作半徑 0.85 m）。
  驗證：experiments/g17_t2_pilot_20261108/g17c_slot_check.py（6 格 × yaw 4 × TCP 高 0.10/0.20 m 全部 IK＋碰撞通過；
        0.03 m 夾爪張開時指墊碰桌、0.05 m 起通過）。
  依 SLOTS 順序：先跳過被占的格（X 的 xy 凸包放到該格後與其他物體凸包距離 < CLEAR 2 cm，規則同 g12 spot），
  再做 grasp_g17.place 完整放置運動檢查（IK、碰撞、RRT、下放、開爪、退回；同 g17），第一個通過者為放置位置。
  全不通過 → gate=no_spot（回饋 "no free spot on the table"，同 g12/g17）。
  放置：X 的 xy 質心對準格中心、最低點貼桌＋PLACE_OFFSET。
另沿用 g17b 的 IK 種子修正（import grasp_oracle_g17b 時套用：種子超出 Webots 關節範圍先 ±360° 再截邊界；解仍受原範圍限制）。
grasp、place(X, Oj) 與 g17 完全相同。指令格式同 grasp_oracle_g17.py。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import faithful_v2 as F2                       # noqa: E402
import grasp_g17 as G17                        # noqa: E402
import grasp_gen_v3 as GG3                     # noqa: E402
import grasp_oracle_g11 as O11                 # noqa: E402
import grasp_oracle_g12 as O12                 # noqa: E402
import grasp_oracle_g17b as O17b               # noqa: E402,F401  （import 即套用 IK 種子修正）

C = G17.C
SLOTS = [("L1", (-0.15, 0.55)), ("L2", (0.00, 0.55)), ("L3", (0.15, 0.55)),
         ("R1", (-0.15, -0.55)), ("R2", (0.00, -0.55)), ("R3", (0.15, -0.55))]
if C.ik_all is not O17b.ik_all_fixed:
    raise RuntimeError("IK 種子修正未套用")


def place_slot(S, x, present, sg2, m2, objs, moved, q, grip):
    from shapely.affinity import translate
    c = np.asarray(sg2["nodes"][x]["centroid_m"], float)
    hx = O11.hull(m2[x])
    others = [O11.hull(m2[i]) for i in present if i != x]
    dz = -float(m2[x].vertices[:, 2].min()) + G17.PLACE_OFFSET
    tried = []
    for name, (sx, sy) in SLOTS:
        dd = [sx - c[0], sy - c[1], dz]
        dmin = min((translate(hx, dd[0], dd[1]).distance(o) for o in others), default=float("inf"))
        if dmin < O12.CLEAR:
            tried.append(dict(slot=name, gate="occupied", dmin=dmin)); continue
        r = G17.place(S, x, present, m2, objs, q, grip, dd)
        tried.append(dict(slot=name, gate=r["gate"], dmin=dmin))
        if r["ok"]:
            prev = np.asarray(moved.get(x, [0, 0, 0]), float)
            return dict(r, slot=name, spot_dist=dmin, new_moved=(prev + np.asarray(dd)).tolist(), slots_tried=tried)
    return dict(ok=False, gate="no_spot", slots_tried=tried)


def main():
    S = F2.Server()
    Gr = G17.Gripper(S)
    cache = {}
    print("READY", flush=True)
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if d["cmd"] == "home":
                    print(json.dumps(dict(q=list(map(float, G17.S1.HOME_DEG)))), flush=True); continue
                sc, x = d["scene"], int(d["target"]); present = sorted(set(map(int, d["present"])))
                moved = {int(k): v for k, v in d["moved"].items()}; on = {(int(a), int(b)) for a, b in d["on"]}
                if x not in present:
                    raise ValueError(f"target O{x} 不在 present {present}")
                if sc not in cache:
                    sg, meshes, _ = GG3.load_scene(sc)
                    cache[sc] = (sg, meshes)
                sg, meshes = cache[sc]
                sg2, m2 = O11.apply(sg, meshes, moved, on)
                objs = {i: F.obj_msg(f"O{i}", m2[i], C.BASE) for i in m2}
                if d["cmd"] == "grasp":
                    res = G17.grasp(S, Gr, x, present, sg2, m2, objs, d["q"])
                elif d["cmd"] == "place":
                    if d["dest"] == "table":
                        res = place_slot(S, x, present, sg2, m2, objs, moved, d["q"], d["grip"])
                    else:
                        j = int(d["dest"])
                        if j not in present or j == x:
                            raise ValueError(f"dest O{j} 不合法")
                        dd = G17.dd_on(m2, sg2, x, j)
                        res = G17.place(S, x, present, m2, objs, d["q"], d["grip"], dd)
                        prev = np.asarray(moved.get(x, [0, 0, 0]), float)
                        res.update(new_moved=(prev + np.asarray(dd)).tolist(), spot_dist=None)
                else:
                    raise ValueError(f"未知 cmd {d['cmd']}")
            except Exception as e:
                res = dict(error=f"{type(e).__name__}: {e}")
            print(json.dumps(res), flush=True)
    finally:
        S.close()


if __name__ == "__main__":
    main()
