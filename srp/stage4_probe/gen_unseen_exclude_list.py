#!/usr/bin/env python3
"""gen_unseen_exclude_list.py — 由 scene_unseen_overlap_all.csv 產「畫面外死區」排除名單。

★ 新檔(2026-11-26,使用者定案:紅區佔比 > 5% 排除,≤ 5% 留下)。
來源:scene_unseen_overlap_all.csv(scene_unseen_overlap.py 對 4898 場逐物體算;紅區 = 12 視角中 ≥2 視角畫面外,
      整個雕刻格子;GT 實體 = eval_mesh.solid_mesh_occ use_cache=False,取樣無種子,邊界 voxel 可差 1–2)。
規則:場內任一物體 n_red / n_solid > 0.05 → 排除。名單以此 CSV 為準,之後不要重算。
輸出:unseen_exclude_gt5pct.txt(一行一場)、unseen_exclude_gt5pct.csv(場、最嚴重物體、紅區/實體、佔比)。
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "scene_unseen_overlap_all.csv"
THR = 0.05

rows = list(csv.DictReader(open(SRC)))
best = {}
for r in rows:
    f = int(r["n_red"]) / max(int(r["n_solid"]), 1)
    if r["scene"] not in best or f > best[r["scene"]][0]:
        best[r["scene"]] = (f, r)
assert len(best) == 4898, len(best)
ex = sorted(s for s, (f, _) in best.items() if f > THR)
(HERE / "unseen_exclude_gt5pct.txt").write_text("\n".join(ex) + "\n")
with open(HERE / "unseen_exclude_gt5pct.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["scene", "worst_obj", "n_red", "n_solid", "red_frac", "vert_out_frac"])
    for s in ex:
        f, r = best[s]; w.writerow([s, r["obj"], r["n_red"], r["n_solid"], f"{f:.4f}", r["vert_out_frac"]])
print(f"{len(best)} 場中排除 {len(ex)} 場(紅區佔比 > {THR})")
