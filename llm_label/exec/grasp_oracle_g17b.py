#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17b.py — g17b oracle（使用者 2026-11-08：找空位不重要、不該花那麼多時間，丟到某個位置就好，工作空間外也可以）。
grasp_oracle_g17.py 不改；本檔與它只差下面兩點：

1. place(X, "table")：不找空位、不做放置運動檢查，一律成功。X 移到場外固定格（每個物體一格，不重疊）：
     xy = (FAR_X, FAR_Y0 + FAR_DY * X)，最低點貼桌面（z 同 g12 spot：-min z）＋ PLACE_OFFSET。
   夾爪放開（軌跡只有一段 gripper fc→0），手臂姿態不變（q_end = 目前 q），下一步從這個姿態接著規劃。
   使用者確認選項 1：X 仍留在場景圖，座標照實寫在場外（之後再 pick 它會因手臂到不了而失敗）。
   place(X, Oj)、grasp 與 g17 完全相同（呼叫 grasp_g17）。
2. 修 1（篩題第 15 題 stkb3_scene0011 O2→O0 報 "Initial guess is outside of provided bounds"）：
   stage1c_moveit.ik_all 用 Webots 關節範圍當 least_squares bounds，但種子 q_prev 是 MoveIt 姿態（MoveIt 範圍較寬），可能落在範圍外。
   本行程把 C.ik_all 包一層：只修種子——超出範圍的關節先 ±360° 換進範圍，仍不行就截到邊界內 1e-9 rad；
   IK 解仍受原範圍限制；解的排序改回用原本 q_prev 的距離（與原函式語意相同）。手臂起點 q（RRT 起點）不改。
指令格式同 grasp_oracle_g17.py。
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

C = G17.C
FAR_X, FAR_Y0, FAR_DY = 2.0, -1.0, 0.4         # 場外固定格（與 WS_CENTER/BASE 同座標系；離底座 >2 m，手臂到不了）

_ik_all0 = C.ik_all


def seed_fix(q_deg):
    lo, hi = (np.degrees(v) for v in C.G._joint_bounds_rad())
    q = np.array(q_deg, float)
    for j in range(len(q)):
        for w in (0.0, 360.0, -360.0):
            if lo[j] <= q[j] + w <= hi[j]:
                q[j] += w; break
        else:
            q[j] = float(np.clip(q[j], lo[j] + np.degrees(1e-9), hi[j] - np.degrees(1e-9)))
    return list(q)


def ik_all_fixed(T_t, q_prev):
    sols = _ik_all0(T_t, seed_fix(q_prev))
    return sorted(sols, key=lambda q: float(np.linalg.norm(np.array(q) - np.array(q_prev))))


C.ik_all = ik_all_fixed


def place_far(x, m2, moved, q, grip):
    v = m2[x].vertices
    c = v.mean(axis=0)
    dd = np.array([FAR_X - c[0], FAR_Y0 + FAR_DY * x - c[1], -float(v[:, 2].min()) + G17.PLACE_OFFSET])
    prev = np.asarray(moved.get(x, [0, 0, 0]), float)
    fc = float(grip["close_finger"])
    return dict(ok=True, gate="ok", teleport=True, dd=dd.tolist(), new_moved=(prev + dd).tolist(), q_end=list(map(float, q)),
                far_xy=[FAR_X, FAR_Y0 + FAR_DY * x], traj=[dict(kind="gripper", finger_from=fc, finger_to=0.0)])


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
                        res = place_far(x, m2, moved, d["q"], d["grip"])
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
