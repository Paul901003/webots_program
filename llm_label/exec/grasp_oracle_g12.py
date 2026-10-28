#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g12.py — 同 grasp_oracle_g11（grasp / spot 兩指令、介面相同），唯一差異：空位規則改「工作空間球內、離其他物體最遠」。

使用者 2026-10-28 確認（自訂，論文無）：
  候選＝以目標目前 xy 為原點的 2 cm 網格點中，放下後目標重心（scene_graph centroid_m + 平移）落在工作空間球內者
    （球心世界座標 WS_CENTER (0.35, 0, 0)、半徑 WS_R 0.35 m；PIPELINE.md「物體中心 [x_offset,0,0]、sphere_r = cam_r − ws_offset」，
    plan_check_prim 的 in_workspace 同定義；此球為拍攝流程的工作範圍，未以 IK 驗證可達）。
    （最初版用「目前 xy 半徑 0.30 m」：實測 stkb3_0001 O1 被推到 +0.30 m 後再拿起無 IK 解，使用者 2026-10-28 改用工作空間球。）
  目標用目前姿態、平移到底部貼齊桌面（z=0）。
  選「目標 xy 凸包到其他 present 物體 xy 凸包最小距離」最大者；同距離取離目前 xy 較近者（再依 dx、dy）。
  最大的最小距離 < CLEAR 0.02 m → ok=False（no free spot）。可達性不檢查（place 手臂運動不檢查，限制）。
g11 的 grasp 指令、apply()、hull() 原樣沿用（import，不改舊檔）。
"""
import json
import sys
from pathlib import Path

import numpy as np
from shapely.affinity import translate

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_gen_v3 as GG3                     # noqa: E402
import grasp_llm3 as GL                        # noqa: E402
import grasp_oracle_g11 as O11                 # noqa: E402

C, GRID, CLEAR = O11.C, O11.GRID, O11.CLEAR
WS_CENTER, WS_R = np.array([0.35, 0.0, 0.0]), 0.35


def spot_far(meshes2, x, present, centroid):
    """centroid：目標目前重心（世界座標，已含既有平移）。"""
    hx = O11.hull(meshes2[x])
    others = [O11.hull(meshes2[i]) for i in present if i != x]
    dz = -float(meshes2[x].vertices[:, 2].min())
    c = np.asarray(centroid, float)
    k = int(np.ceil((np.linalg.norm(c[:2] - WS_CENTER[:2]) + WS_R) / GRID))
    best = None
    for dx in range(-k, k + 1):
        for dy in range(-k, k + 1):
            r = np.hypot(dx, dy) * GRID
            if np.linalg.norm(c + np.array([dx * GRID, dy * GRID, dz]) - WS_CENTER) > WS_R:
                continue
            h = translate(hx, dx * GRID, dy * GRID)
            dmin = min((h.distance(o) for o in others), default=float("inf"))
            key = (-dmin, round(r, 6), dx, dy)
            if best is None or key < best[0]:
                best = (key, [dx * GRID, dy * GRID, dz], dmin)
    if best is None or best[2] < CLEAR:
        return None, None
    return best[1], best[2]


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
                    sg, meshes, _ = GG3.load_scene(sc)
                    cache[sc] = (sg, meshes)
                sg, meshes = cache[sc]
                sg2, m2 = O11.apply(sg, meshes, moved, on)
                if d["cmd"] == "grasp":
                    objs = {i: F.obj_msg(f"O{i}", m2[i], C.BASE) for i in m2}
                    res = GL.grasp(S, x, present, sg2, m2, objs)
                elif d["cmd"] == "spot":
                    dd, dmin = spot_far(m2, x, present, sg2["nodes"][x]["centroid_m"])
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
