#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""g17h_place_obj_diag.py — 查 g17h_lazy「放到物體上」失敗（使用者 2026-11-09「查」）。只讀、只印，不跑 MoveIt。
資料：data/eval/llm_label_tasks_t2_g17h_lazy_feasible/tasks.json（tasks＋excluded 的 oracle_steps）中每次 place(X, Oj)。
結果分組：ok / no_ik（放置姿態 IK 無解）/ 每個 IK 解停在哪（collision、no_path:prep_no_ik、no_path:<stage>）。
放置位置（由場景重算，規則同 grasp_g17.dd_on：X 的 xy 質心對準 j 質心、X 最低點＝j 最高點＋0.1 mm；j 為參考解的底座 B，參考解中 B 不會被移動）：
  r＝j 質心離底座 (−0.4, 0) 的水平距離；z_top＝放好後 X 最高點；z_pad≈放好後指墊中點高度＝z_top − depth＋delta（只對 θ90 夾法：
  入口在 X 最高點正上方的假設＝待驗證，故另列）。網格：grasp_gen_v3.load_scene（世界座標，場景初始位置；X 只平移不影響高度差）。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label" / "exec"))
import grasp_gen_v3 as GG3                     # noqa: E402

D = json.loads((REPO / "data/eval/llm_label_tasks_t2_g17h_lazy_feasible/tasks.json").read_text())
BASE = np.array([-0.4, 0.0])
rows, cache = [], {}
for t in D["tasks"] + D["excluded"]:
    for i, s in enumerate(t["oracle_steps"]):
        if s["cmd"] != "place" or s["dest"] == "table":
            continue
        g = t["oracle_steps"][i - 1]
        if g["cmd"] != "grasp" or g["target"] != s["target"]:
            raise RuntimeError(f"{t['scene']} 第 {i} 步 place 前一步不是同物體 grasp")
        if t["scene"] not in cache:
            cache[t["scene"]] = GG3.load_scene(t["scene"])
        sg, meshes, _ = cache[t["scene"]]
        x, j = s["target"], s["dest"]
        cj = np.array(sg["nodes"][j]["centroid_m"])
        hx = float(np.ptp(meshes[x].vertices[:, 2])); topj = float(meshes[j].vertices[:, 2].max())
        z_top = topj + 1e-4 + hx
        if s["ok"]:
            res = "ok"
        elif s["gate"] == "no_ik":
            res = "no_ik"
        else:
            res = "|".join(sorted({a["gate"] + (":" + a["stage"] if a.get("stage") else "") for a in s["attempts"]}))
        rows.append(dict(res=res, theta=g["theta"], r=float(np.linalg.norm(cj[:2] - BASE)), z_top=z_top,
                         z_pad=z_top - g["depth"] + g["delta"] if g["theta"] == 90.0 else None, hx=hx, topj=topj,
                         n_att=len(s["attempts"])))
print(f"place(X, Oj) 共 {len(rows)} 次（{len(D['tasks']) + len(D['excluded'])} 題）")
grp = defaultdict(list)
for r in rows:
    grp[r["res"]].append(r)


def q(v):
    v = np.array(v) * 100
    return f"{v.min():.1f} / {np.median(v):.1f} / {v.max():.1f}" if len(v) else "-"


print("結果\t次數\tθ90/75/60\tr 底座距離 cm（最小/中位/最大）\tz_top 放好後X頂 cm\tz_pad θ90 指墊中點 cm\tB 頂 cm\tX 高 cm")
for k, L in sorted(grp.items(), key=lambda kv: -len(kv[1])):
    th = "/".join(str(sum(r["theta"] == a for r in L)) for a in (90.0, 75.0, 60.0))
    print(k, len(L), th, q([r["r"] for r in L]), q([r["z_top"] for r in L]), q([r["z_pad"] for r in L if r["z_pad"] is not None]),
          q([r["topj"] for r in L]), q([r["hx"] for r in L]), sep="\t")
print("\n依底座距離 r 分箱：每箱 ok / no_ik / 其他失敗")
for lo in np.arange(0.40, 1.05, 0.05):
    L = [r for r in rows if lo <= r["r"] < lo + 0.05]
    if L:
        print(f"  {lo * 100:.0f}–{(lo + 0.05) * 100:.0f} cm\t{sum(r['res'] == 'ok' for r in L)}\t{sum(r['res'] == 'no_ik' for r in L)}\t"
              f"{sum(r['res'] not in ('ok', 'no_ik') for r in L)}")
print("\n依放好後 X 頂高 z_top 分箱：每箱 ok / no_ik / 其他失敗")
for lo in np.arange(0.0, 0.45, 0.05):
    L = [r for r in rows if lo <= r["z_top"] < lo + 0.05]
    if L:
        print(f"  {lo * 100:.0f}–{(lo + 0.05) * 100:.0f} cm\t{sum(r['res'] == 'ok' for r in L)}\t{sum(r['res'] == 'no_ik' for r in L)}\t"
              f"{sum(r['res'] not in ('ok', 'no_ik') for r in L)}")
print("\n底座距離 r ≥ 80 cm：r 分箱 × z_top 分箱（ok / no_ik / 其他失敗）")
for lo in np.arange(0.80, 1.05, 0.05):
    for zl in np.arange(0.0, 0.50, 0.10):
        L = [r for r in rows if lo <= r["r"] < lo + 0.05 and zl <= r["z_top"] < zl + 0.10]
        if L:
            print(f"  r {lo * 100:.0f}–{(lo + 0.05) * 100:.0f}\tz_top {zl * 100:.0f}–{(zl + 0.1) * 100:.0f} cm\t{sum(r['res'] == 'ok' for r in L)}\t"
                  f"{sum(r['res'] == 'no_ik' for r in L)}\t{sum(r['res'] not in ('ok', 'no_ik') for r in L)}")
