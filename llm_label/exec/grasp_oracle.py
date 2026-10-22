#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle.py — 常駐子行程：給定（場景、目標、目前在場物體），用 grasp_gen_v3 的規則判定目標可不可夾

使用者 2026-10-22 確認（規格二修訂版：按需驗證）：規劃檢查器遇到 pick(X) 才呼叫本程式。
  候選規則 = grasp_gen_v3（--closing-allow-target：合爪全程允許夾爪↔目標；桌面、其他物體不允許；
    --closing-raise-support：合爪碰支撐物也上抬夾取點，2026-10-22 加；
    --entry-hull：入射點對目標凸包打射線，2026-10-22 加；--clear-support：候選指墊高於支撐物頂面，2026-10-22 加）。
  MoveIt 場景 = 只放「在場物體」的 GT 網格（已被 place 的物體不在場，規格限制：假設放到不擋路的位置）。
  抬起 ACM 的支撐物 = 在場物體中 scene_graph on[X][Z]=1 者。
  依候選排序取第一個全通過者（同 grasp_gen_v3）；沒有則 blockers = 被拒紀錄接觸中出現的「X 以外的場景物體」。
協定：stdin 一行一個 JSON：{"scene", "target": int, "present": [int...]}
      stdout 一行一個 JSON：{"graspable", "chosen": {axis, theta, h_sign, grasp_point, close_finger, delta} | null,
                             "blockers": [int...], "n_candidates", "n_checks"(本次 MoveIt 檢查數), "n_ik_rejected"}
  啟動完成印 "READY"。錯誤回 {"error": ...}（呼叫端 raise）。
需求：move_group 已啟動（ROS_DOMAIN_ID=58 Bullet + camfix）、shell 已 source ROS2。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_gen as GG                         # noqa: E402
import grasp_gen_v3 as GG3                     # noqa: E402

S1, C = GG.S1, GG.C
MAX_IDS = 50                                   # 每次先移除 O0..O49（不同場景共用 id）


def main():
    GG3.CLOSING_ALLOW_TARGET = True
    GG3.CLOSING_RAISE_SUPPORT = True               # 2026-10-22 使用者定案：碰支撐物也上抬
    GG3.ENTRY_HULL = True                          # 2026-10-22 使用者定案：入射點用目標凸包（修空心杯算到杯底）
    GG3.CLEAR_SUPPORT = True                       # 2026-10-22 使用者定案：候選指墊須高於支撐物頂面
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
                if x not in present:
                    raise ValueError(f"target O{x} 不在 present {present}")
                if sc not in cache:
                    sg, meshes, names = GG3.load_scene(sc)
                    cache[sc] = (sg, meshes, names, {i: F.obj_msg(f"O{i}", meshes[i], C.BASE) for i in range(len(names))})
                sg, meshes, names, objs_all = cache[sc]
                n0 = S.n_checks
                w = S.scene([objs_all[i] for i in present], [f"O{i}" for i in range(MAX_IDS)]); S.acm()
                if sorted(int(o[1:]) for o in w if o.startswith("O")) != present:
                    raise RuntimeError(f"world 物體 {w} != present {present}")
                oid = f"O{x}"
                supports = [z for z in present if sg["on"][x][z]]
                c = np.array(sg["nodes"][x]["centroid_m"])
                cands, _ = GG.candidates(meshes[x], c)
                chosen, rej = None, []
                for cd in cands:
                    if "skipped" in cd:
                        continue
                    r = GG3.eval_cand(S, x, oid, cd, c, meshes[x], meshes, supports, objs_all)
                    if r["ok"]:
                        chosen = dict(axis=cd["axis"], theta=cd["theta"], h_sign=cd["h_sign"], grasp_point=r["grasp_point"],
                                      close_finger=r["close_finger"], delta=r["delta"]); break
                    rej += r.get("rejected", [])
                blockers = set()
                if chosen is None:
                    for rj in rej:
                        for c1, c2, _ in rj.get("contacts", []):
                            blockers |= {int(b[1:]) for b in (c1, c2) if b.startswith("O") and b[1:].isdigit() and b != oid}
                S.scene([], [f"O{i}" for i in range(MAX_IDS)]); S.acm()
                res = dict(graspable=chosen is not None, chosen=chosen, blockers=sorted(blockers), n_candidates=len(cands),
                           n_checks=S.n_checks - n0, n_ik_rejected=len(rej))
            except Exception as e:
                res = dict(error=f"{type(e).__name__}: {e}")
            print(json.dumps(res), flush=True)
    finally:
        S.close()


if __name__ == "__main__":
    main()
