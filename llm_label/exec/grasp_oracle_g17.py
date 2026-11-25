#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17.py — g17 檢查器的幾何 oracle（常駐子行程；使用者 2026-11-08 確認 g17 規格；g11/g12 oracle 不改）。

指令（stdin 一行 JSON → stdout 一行 JSON；啟動印 READY）：
  {"cmd":"grasp", "scene", "target", "present", "moved", "on", "q":[6 deg]}  → grasp_g17.grasp（從 q 出發）
  {"cmd":"place", "scene", "target", "present", "moved", "on", "q", "grip", "dest":"table"|<int>}
      dest="table"：候選＝grasp_g17.spots_ordered（同 g12 spot_far 的格子與排序；第一名須等於 spot_far，否則 raise），
        依序做放置運動檢查，第一個通過者為空位（使用者 2026-11-08：選到手臂到不了的位置＝選錯）；全不通過 → no_spot。z 加 PLACE_OFFSET；
      dest=j：dd＝grasp_g17.dd_on（xy 對準 j 質心、最低點高於 j 最高點 0.1 mm）。→ grasp_g17.place
  {"cmd":"home"} → {"q": HOME_DEG}（stage1_poses_ik，起始姿態）
  moved／on 為目前狀態；目標 X 被夾著時 moved 仍是夾取前的位置（grip 由 grasp 回傳）。
move_group：FCL＋nodup（llm_label/moveit/planning_camfix_nodup_launch.py，ROS_DOMAIN_ID=59）。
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

C = G17.C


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
                        spots = G17.spots_ordered(m2, x, present, sg2["nodes"][x]["centroid_m"])
                        sp0 = O12.spot_far(m2, x, present, sg2["nodes"][x]["centroid_m"])[0]
                        if spots and [round(v, 9) for v in spots[0][0]] != [round(v, 9) for v in sp0]:
                            raise RuntimeError(f"spots_ordered 第一名 {spots[0][0]} != spot_far {sp0}")
                        res, tried = None, []
                        for rank, (dd0, dmin) in enumerate(spots):
                            dd = list(np.asarray(dd0, float) + np.array([0, 0, G17.PLACE_OFFSET]))
                            r = G17.place(S, x, present, m2, objs, d["q"], d["grip"], dd)
                            tried.append(dict(rank=rank, dd=dd, dmin=dmin, gate=r["gate"]))
                            if r["ok"]:
                                res = dict(r, spot_rank=rank, spot_dist=dmin); break
                        if res is None:
                            print(json.dumps(dict(ok=False, gate="no_spot", n_spots=len(spots), spots_tried=tried)), flush=True); continue
                        prev = np.asarray(moved.get(x, [0, 0, 0]), float)
                        res.update(new_moved=(prev + np.asarray(res["dd"])).tolist(), n_spots=len(spots), spots_tried=tried)
                        print(json.dumps(res), flush=True); continue
                    else:
                        j = int(d["dest"])
                        if j not in present or j == x:
                            raise ValueError(f"dest O{j} 不合法")
                        dd, dmin = G17.dd_on(m2, sg2, x, j), None
                    res = G17.place(S, x, present, m2, objs, d["q"], d["grip"], dd)
                    prev = np.asarray(moved.get(x, [0, 0, 0]), float)
                    res.update(new_moved=(prev + np.asarray(dd)).tolist(), spot_dist=dmin)
                else:
                    raise ValueError(f"未知 cmd {d['cmd']}")
            except Exception as e:
                res = dict(error=f"{type(e).__name__}: {e}")
            print(json.dumps(res), flush=True)
    finally:
        S.close()


if __name__ == "__main__":
    main()
