#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g11.py — 常駐子行程：g11 的 pick 幾何檢查（grasp_llm3.grasp，不改）＋ 放下物體的桌面空位。

使用者 2026-10-28 確認（g11）：放下的物體留在場景、可再拿起；空位由程式自動算（論文無此做法，自訂）。
stdin 一行一個 JSON（舊 grasp_oracle_llm3.py 不改）：
  {"cmd": "grasp", "scene", "target", "present", "moved": {"<id>": [dx,dy,dz]}, "on": [[a,b],...]}
     → grasp_llm3.grasp 的回傳。場景以 moved 平移各物體網格（含 centroid_m）、on 以目前狀態取代 scene_graph 的 on（決定支撐物）。
  {"cmd": "spot", "scene", "target", "present", "moved", "on"}
     → {"ok": bool, "new_moved": [dx,dy,dz]（目標的總平移，含既有）, "dist": 與其他物體 xy 凸包最小距離, "shift_xy": 本次 xy 位移}
  空位規則（自訂）：目標用目前姿態，平移到底部貼齊桌面（z=0；網格為世界座標、桌面 z=0）；xy 在 2 cm 網格上搜尋（半徑 SEARCH_R），
    目標 xy 凸包與其他 present 物體（目前位置）的 xy 凸包距離 ≥ CLEAR；符合者取離目標目前 xy 最近者（同距離依 dx、dy 排序）。
    找不到 → ok=False。place 本身的手臂運動不檢查（限制）。
  啟動完成印 "READY"。錯誤回 {"error": ...}。
需求：move_group 已啟動（ROS_DOMAIN_ID=58 Bullet + camfix）、shell 已 source ROS2。
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from shapely.affinity import translate
from shapely.geometry import MultiPoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_gen as GG                         # noqa: E402
import grasp_gen_v3 as GG3                     # noqa: E402  (load_scene)
import grasp_llm3 as GL                        # noqa: E402

C = GG.C
GRID, CLEAR, SEARCH_R = 0.02, 0.02, 0.30


def apply(sg, meshes, moved, on):
    """回傳 (sg2, meshes2)：moved 平移網格與 centroid_m；on 取代。"""
    N = len(sg["nodes"])
    m2 = {i: (trimesh.Trimesh(meshes[i].vertices + np.asarray(moved[i]), meshes[i].faces, process=False) if i in moved else meshes[i])
          for i in meshes}
    nodes = [dict(n, centroid_m=list(np.asarray(n["centroid_m"]) + np.asarray(moved.get(n["id"], [0, 0, 0])))) for n in sg["nodes"]]
    onm = [[1 if (a, b) in on else 0 for b in range(N)] for a in range(N)]
    return dict(sg, nodes=nodes, on=onm), m2


def hull(m):
    return MultiPoint(m.vertices[:, :2]).convex_hull


def spot(meshes2, x, present):
    hx = hull(meshes2[x])
    others = [hull(meshes2[i]) for i in present if i != x]
    dz = -float(meshes2[x].vertices[:, 2].min())
    k = int(round(SEARCH_R / GRID))
    offs = sorted(((dx * GRID, dy * GRID) for dx in range(-k, k + 1) for dy in range(-k, k + 1)
                   if np.hypot(dx, dy) * GRID <= SEARCH_R + 1e-9), key=lambda d: (round(np.hypot(*d), 6), d[0], d[1]))
    for dx, dy in offs:
        h = translate(hx, dx, dy)
        dmin = min((h.distance(o) for o in others), default=float("inf"))
        if dmin >= CLEAR:
            return [dx, dy, dz], dmin
    return None, None


def main():
    S = F.Server()
    cache = {}
    print("READY", flush=True)
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line); sc, x = d["scene"], int(d["target"]); present = sorted(set(map(int, d["present"])))
                moved = {int(k): v for k, v in d["moved"].items()}; on = {(int(a), int(b)) for a, b in d["on"]}
                if x not in present:
                    raise ValueError(f"target O{x} 不在 present {present}")
                if sc not in cache:
                    sg, meshes, names = GG3.load_scene(sc)
                    cache[sc] = (sg, meshes)
                sg, meshes = cache[sc]
                sg2, m2 = apply(sg, meshes, moved, on)
                if d["cmd"] == "grasp":
                    objs = {i: F.obj_msg(f"O{i}", m2[i], C.BASE) for i in m2}
                    res = GL.grasp(S, x, present, sg2, m2, objs)
                elif d["cmd"] == "spot":
                    dd, dmin = spot(m2, x, present)
                    prev = np.asarray(moved.get(x, [0, 0, 0]), float)
                    res = (dict(ok=False) if dd is None else
                           dict(ok=True, new_moved=(prev + np.asarray(dd)).tolist(), dist=dmin, shift_xy=dd[:2]))
                else:
                    raise ValueError(f"未知 cmd {d['cmd']}")
            except Exception as e:
                res = dict(error=f"{type(e).__name__}: {e}")
            print(json.dumps(res), flush=True)
    finally:
        S.close()


if __name__ == "__main__":
    main()
