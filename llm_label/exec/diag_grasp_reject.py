#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_grasp_reject.py — 唯讀診斷：用 grasp_oracle 同一套規則（grasp_gen_v3 + 三個旗標）逐候選評估，印出結果與被拒原因

使用者 2026-10-22 確認（--entry-hull、--clear-support 驗證步驟；兩者預設皆開，同 oracle）。不寫任何檔案。
每個 <scene>:<target>[:<present，逗號分隔；省略＝只剩目標>]：
  每個候選：axis / theta / h_sign、入射點 z、結果（ok 或 reason）、ok 時的夾取點 z 與 δ；
  彙總：被拒紀錄的 stage 次數、接觸對（每筆紀錄取前 3 對）次數。
  註：與 oracle 不同，本程式**不在第一個可行候選停下**，會評估全部候選（看分布用）。
需求：move_group 已啟動（ROS_DOMAIN_ID=58 Bullet + camfix）、shell 已 source ROS2。
用法：ROS_DOMAIN_ID=58 llm_label/exec/diag_grasp_reject.py stkb3_scene0022:1 stkb3_scene0006:1:0,1,2 [--no-entry-hull]
"""
import argparse
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_gen as GG                         # noqa: E402
import grasp_gen_v3 as GG3                     # noqa: E402

C, D = GG.C, GG.D
MAX_IDS = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+")
    ap.add_argument("--no-entry-hull", action="store_true")
    a = ap.parse_args()
    GG3.CLOSING_ALLOW_TARGET = True; GG3.CLOSING_RAISE_SUPPORT = True; GG3.ENTRY_HULL = not a.no_entry_hull; GG3.CLEAR_SUPPORT = True
    S = F.Server()
    try:
        for it in a.items:
            p = it.split(":"); sc, x = p[0], int(p[1])
            sg, meshes, names = GG3.load_scene(sc)
            present = sorted(map(int, p[2].split(","))) if len(p) > 2 else [x]
            objs = {i: F.obj_msg(f"O{i}", meshes[i], C.BASE) for i in range(len(names))}
            S.scene([objs[i] for i in present], [f"O{i}" for i in range(MAX_IDS)]); S.acm()
            m, oid = meshes[x], f"O{x}"
            c = np.array(sg["nodes"][x]["centroid_m"])
            supports = [z for z in present if sg["on"][x][z]]
            print(f"== {sc} {oid} {names[x]} present={present} supports={supports} entry_hull={GG3.ENTRY_HULL} "
                  f"z[{m.vertices[:, 2].min():.3f},{m.vertices[:, 2].max():.3f}] "
                  f"指墊最低高度下限={max([0.0] + [float(meshes[z].vertices[:, 2].max()) for z in supports]) + GG.TABLE_CLEAR:.3f}", flush=True)
            cands, _ = GG.candidates(m, c)
            stage, pairs, n0 = collections.Counter(), collections.Counter(), S.n_checks
            for cd in cands:
                if "skipped" in cd:
                    print(f"  {cd['axis']:5s} 略過：{cd['skipped']}（寬 {cd['width']:.3f}）"); continue
                e = D.entry_point(m.convex_hull if GG3.ENTRY_HULL else m, c, cd["u"])
                r = GG3.eval_cand(S, x, oid, cd, c, m, meshes, supports, objs)
                res = "ok" if r["ok"] else r["reason"]
                extra = f" 夾取點 z={r['grasp_point'][2]:.3f} δ={r['delta']:.3f}" if r.get("grasp_point") else ""
                print(f"  {cd['axis']:5s} θ{cd['theta']:4.0f} h{cd['h_sign']:+d} 入射 z={e[2]:.3f} → {res}{extra}", flush=True)
                for rj in r.get("rejected", []):
                    stage[rj["stage"]] += 1
                    for c1, c2, _ in rj.get("contacts", [])[:3]:
                        pairs[(c1, c2)] += 1
            print(f"  被拒階段 {dict(stage)}；接觸對 {dict(pairs.most_common(8))}；MoveIt 檢查 {S.n_checks - n0}", flush=True)
            S.scene([], [f"O{i}" for i in range(MAX_IDS)]); S.acm()
    finally:
        S.close()


if __name__ == "__main__":
    main()
