#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""export_lift_cases_v3bbox.py — 把 arm 的 80 題(lift_cases_for_gnn.json,c4 群號)對應到新實例(v3 p0.9 + 預測長框)。

★ 新檔(2026-11-27,使用者選「交給 arm 用 80 題驗證」)。唯讀;寫本目錄 lift_cases_v3bbox.json(已存在 raise)。
- 排除:場景在 unseen_exclude_gt5pct.txt(546 場)或 nb6_scene0111/0056 → 不參與(使用者 11-26:這些場不參與任何計算)。
- 對應:題目的物體以 GT 名稱指定(c4 題目原本就帶 gt_name)。新實例 → 物體 = 實例在長框標籤中的 voxel,用 GT 長框標籤多數決;
  同一物體對到多個實例時取 voxel 最多者,其餘列在 extra。(只用來把「題目要夾的物體」對到新實例號,與 c4 題目用 GT 名稱定義一致。)
- 輸出每題:scene、key、group、inst_root(srp_hull_predbboxgrow_v3p9_<g>)、target{gt_name,new_label,extra}、supports[{gt_name,new_label}]。
- 新 root 的 labels:1..N 實例、N+1 重疊、N+2 邊界、0 未涵蓋(全 occupancy,含內部);overlap_members(uint64 位元)、inst_zc(各實例 z 質心)。
  夾取規則:夾走 i → 帶走 labels==i 的 voxel + overlap 中 i 為成員且 inst_zc 最高者的 voxel。
"""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3]; EV = R / "data" / "eval"
SRC = Path("/home/cho/webots_program_arm/llm_label/experiments/task_design_20261115/closedform/lift_cases_for_gnn.json")
OUT = Path(__file__).resolve().parent / "lift_cases_v3bbox.json"
if OUT.exists():
    raise FileExistsError(OUT)
keep = set((R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split())
rows, dropped = [], []
for c in json.loads(SRC.read_text())["rows"]:
    sc = c["scene"]
    if sc not in keep:
        dropped.append(dict(scene=sc, key=c["key"], group=c["group"])); continue
    g = sc.split("_")[0].rstrip("0123456789"); root = f"srp_hull_predbboxgrow_v3p9_{g}"
    z = np.load(EV / root / sc / "instances.npz"); M = len(json.loads(str(z["build_meta"]))["labelmap"]); pl = z["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gl = gz["labels"]
    by = {}
    for k in range(1, M + 1):
        t = gl[pl == k]; t = t[(t >= 1) & (t <= N)]
        if t.size:
            by.setdefault(i2n[int(np.bincount(t).argmax())], []).append((int((pl == k).sum()), k))
    def m(name):
        L = sorted(by.get(name, []), reverse=True)
        return dict(gt_name=name, new_label=(L[0][1] if L else None), extra=[k for _, k in L[1:]])
    rows.append(dict(group=c["group"], scene=sc, key=c["key"], inst_root=root, hull_root="srp_hull_mv2_v12_am1",
                     target=m(c["target"]["gt_name"]), supports=[m(s["gt_name"]) for s in c["supports"] if s["gt_name"]],
                     c4=dict(inst_root=c["inst_root"], target_label=c["target"]["c4_label"])))
OUT.write_text(json.dumps(dict(rows=rows, dropped_excluded_scenes=dropped, build_meta=dict(
    script="srp/stage5_gnn/eval_mk/export_lift_cases_v3bbox.py", src=str(SRC),
    grasp_rule="夾走 i → labels==i 的 voxel + overlap_members 含 i 且 inst_zc 最高者的 voxel")), ensure_ascii=False, indent=1))
from collections import Counter
print("保留", len(rows), Counter(r["group"] for r in rows), "| 排除", len(dropped), Counter(d["group"] for d in dropped),
      "| target 沒對到", sum(r["target"]["new_label"] is None for r in rows), "| target 多實例", sum(bool(r["target"]["extra"]) for r in rows))
