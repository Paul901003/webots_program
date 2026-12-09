#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""summarize_A_cross_object.py — 分群 A（進網路前）逐群跨物體統計（使用者 2026-12-09「網路訓練前過渡分割是否有跨物體的結果有存嗎」）。★ 新檔，只讀。
輸入：data/eval/srp_stage_records_mvssurf/A_grouping_groups.csv（stage_records.py 產；build_meta 見 A_grouping.json，
  root＝srp_hull_semclusterMVSSe2_r640f16_am1、真值＝srp_hull_meshowner_am1、4,350 場）。只含有群號的修正殼表面 voxel；接觸面 voxel 不算任何物體。
定義：跨物體群＝n_objs ≥ 2（含 ≥2 個物體的真實 voxel，1 個也算）；次要 voxel ≈ n_real ×（1 − main_share）（main_share 取 4 位小數，近似）。
輸出 RESULT_A_grouping_cross_object.md（已存在 raise）。
"""
import csv, collections, datetime, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
D = HERE.parents[2] / "data" / "eval" / "srp_stage_records_mvssurf"
OUT = HERE / "RESULT_A_grouping_cross_object.md"
if OUT.exists():
    raise FileExistsError(OUT)
meta = json.loads((D / "A_grouping.json").read_text())
if meta["root"] != "srp_hull_semclusterMVSSe2_r640f16_am1" or int(meta["n_scenes"]) != 4350:
    raise RuntimeError(f"來源不符：{meta}")
C = collections.defaultdict(collections.Counter); n = 0
for r in csv.DictReader(open(D / "A_grouping_groups.csv")):
    n += 1; c = C[r["group"]]; c["群"] += 1; real = int(r["n_real"])
    if real == 0:
        c["無真實"] += 1; continue
    c["有真實"] += 1; c["真實voxel"] += real
    if int(r["n_objs"]) >= 2:
        ms = float(r["main_share"]); c["跨物體"] += 1; c["次要"] += round(real * (1 - ms))
        c["主<0.8"] += ms < 0.8; c["主<0.5"] += ms < 0.5
if n != int(meta["n_groups"]):
    raise RuntimeError(f"群數 {n} ≠ meta {meta['n_groups']}")
L = ["# 分群 A（進網路前）跨物體群統計", "",
     f"- 產生：{Path(__file__).name}（{datetime.datetime.now().isoformat(timespec='seconds')}）；來源 {D.relative_to(HERE.parents[2])}/A_grouping_groups.csv（{meta['script']}，{meta['when']}）；{meta['n_scenes']} 場、{n} 群。",
     "- 跨物體群＝含 ≥2 個物體真實 voxel（1 個也算，寬鬆）；次要 voxel 為近似（main_share 4 位小數）。網路只合併不拆，跨物體群內的混入之後修不掉。", "",
     "| 組 | 群 | 無真實 voxel 的群（全鬼影／接觸面） | 有真實 voxel 的群 | 跨 ≥2 物體 | 佔有真實群 | 主物體佔比 <80% | 主物體佔比 <50% | 次要 voxel（近似） | 真實 voxel | 次要佔真實 |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    c = C[g]
    L.append(f"| {g} | {c['群']} | {c['無真實']} | {c['有真實']} | {c['跨物體']} | {c['跨物體']/c['有真實']:.2%} | {c['主<0.8']} | {c['主<0.5']} | {c['次要']} | {c['真實voxel']} | {c['次要']/c['真實voxel']:.2%} |")
OUT.write_text("\n".join(L) + "\n"); print("\n".join(L))
