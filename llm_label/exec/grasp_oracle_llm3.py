#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_llm3.py — 常駐子行程：pick(X) 在 present 場景下的 LLM³ 式幾何檢查（grasp_llm3.grasp）

使用者 2026-10-27 確認（g5 規格）。介面同 grasp_oracle.py（舊檔不改）：
  stdin 一行一個 JSON：{"scene", "target": int, "present": [int...]}
  stdout 一行一個 JSON：grasp_llm3.grasp 的回傳（graspable, chosen, supports, candidates（每候選每 IK 解的關卡紀錄）,
    summary（失敗時：cand_outcomes / attempt_gates / collision_objs / closing_objs / categories）, n_checks, t_plan_joint, t_cartesian, t_total）
  啟動完成印 "READY"。錯誤回 {"error": ...}（呼叫端 raise）。
需求：move_group 已啟動（ROS_DOMAIN_ID=58 Bullet + camfix）、shell 已 source ROS2。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_gen as GG                         # noqa: E402
import grasp_gen_v3 as GG3                     # noqa: E402  (load_scene)
import grasp_llm3 as GL                        # noqa: E402

C = GG.C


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
                if x not in present:
                    raise ValueError(f"target O{x} 不在 present {present}")
                if sc not in cache:
                    sg, meshes, names = GG3.load_scene(sc)
                    cache[sc] = (sg, meshes, {i: F.obj_msg(f"O{i}", meshes[i], C.BASE) for i in range(len(names))})
                sg, meshes, objs_all = cache[sc]
                res = GL.grasp(S, x, present, sg, meshes, objs_all)
            except Exception as e:
                res = dict(error=f"{type(e).__name__}: {e}")
            print(json.dumps(res), flush=True)
    finally:
        S.close()


if __name__ == "__main__":
    main()
