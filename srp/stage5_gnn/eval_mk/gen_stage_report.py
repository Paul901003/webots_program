#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_stage_report.py — 逐段記錄(data/eval/srp_stage_records_mvssurf/*.csv)彙整:各段各組的洩漏與碎的程度分布,以及網路階段相對分群階段的變化。

★ 新檔(2026-11-28,SPEC_mvssurf_pipeline_20261128.md §7)。唯讀;寫本目錄 RESULT_stage_report_mvssurf.md。
不設對錯門檻:列連續值的分位數;另列「洩漏 > 0 / 5% / 20% / 50%」的物體數只當分布的刻度,不是錯誤定義。
分母 = 該組全部 GT 物體(19,862 個,4,350 場);real_vox = 0 的物體(此段 voxel 集合中沒有它的真實 voxel)另列,不進分位數。
"""
import csv, json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[2]; D = R / "data" / "eval" / "srp_stage_records_mvssurf"
ST = [("舊:分群(原殼)", "OLD_A_grouping"), ("舊:合併 v4 5層", "OLD_B_merge_v4L5"), ("舊:長框", "OLD_C_bbox_v4L5"),
      ("新:分群 A(修正殼)", "A_grouping")] + [(f"新:合併 修正殼圖 BCE s{s}", f"B_merge_s{s}") for s in (0, 1, 2)] + [(f"新:長框 修正殼圖 BCE s{s}", f"C_bbox_s{s}") for s in (0, 1, 2)] + \
     [("新:合併 occ圖 BCE s0", "B_merge_occ_s0"), ("新:合併 occ圖 只有MALIS s0", "B_merge_occmalisOnly")] + \
     [(f"新:合併 occ圖 BCE+MALIS s{s}", k) for s, k in ((0, "B_merge_occmalisBCE"), (1, "B_merge_occmalisBCEs1"), (2, "B_merge_occmalisBCEs2"))] + \
     [(f"新:長框 occ圖 BCE+MALIS s{s}", k) for s, k in ((0, "C_bbox_occmalisBCE"), (1, "C_bbox_occmalisBCEs1"), (2, "C_bbox_occmalisBCEs2"))]
REC = {k: list(csv.DictReader(open(D / f"{k}.csv"))) for _, k in ST}
for _, k in ST:
    if len(REC[k]) != 19862: raise AssertionError(f"{k}: 物體 {len(REC[k])} != 19862")
L = ["# 逐段記錄彙整:分群 → 合併 → 長框(舊管線 vs 新管線 MVS 修正殼)\n",
     f"- 產生:`srp/stage5_gnn/eval_mk/gen_stage_report.py`,{datetime.now().isoformat(timespec='seconds')};來源 `data/eval/srp_stage_records_mvssurf/*.csv`(各附 .json build_meta)。",
     "- 4,350 場、19,862 個 GT 物體;真值 = GT 網格歸屬;接觸面 voxel 不算任何物體。洩漏 = 物體真實 voxel 落在主物體 ≠ 自己的群/實例的比例。",
     "- ⚠ 舊/新 voxel 集合不同(舊 = 原殼上有群號;新 = 修正殼),洩漏是各自集合內的比例。「>5% / >20% / >50%」只是分布刻度,不是錯誤門檻。\n",
     "| 段 | 組 | 物體 | 該段沒有真實 voxel | 沒被找到 | 洩漏 中位 | p90 | p99 | 洩漏>0 | >5% | >20% | >50% | 碎塊數 平均 | 只有1塊 | 最大塊佔比 中位 |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    for nm, k in ST:
        rs = [r for r in REC[k] if r["group"] == g]; v = [r for r in rs if r["leak_pct"] != ""]
        lk = np.array([float(r["leak_pct"]) for r in v]); np_ = np.array([int(r["n_parts"]) for r in v]); ls = [float(r["largest_share"]) for r in v if r["largest_share"] != ""]
        L.append(f"| {nm} | {g} | {len(rs)} | {len(rs)-len(v)} | {sum(r['found']=='0' for r in rs)} | {np.median(lk):.3f} | {np.percentile(lk,90):.3f} | {np.percentile(lk,99):.3f} | "
                 f"{int((lk>0).sum())} | {int((lk>0.05).sum())} | {int((lk>0.2).sum())} | {int((lk>0.5).sum())} | {np_.mean():.2f} | {int((np_==1).sum())} | {np.median(ls):.3f} |")
L += ["\n## 網路階段相對分群階段:同一物體的洩漏變化(B − A)\n", "| 管線 | 組 | 物體(兩段都有真實 voxel) | 洩漏變多 | 不變 | 變少 | 變多者增加量 中位 | 增加 >20 個百分點 |", "|---|---|---|---|---|---|---|---|"]
pairs = [("舊 v4 5層", "OLD_A_grouping", "OLD_B_merge_v4L5")] + [(f"新 修正殼圖 BCE s{s}", "A_grouping", f"B_merge_s{s}") for s in (0, 1, 2)] + \
        [("新 occ圖 BCE s0", "A_grouping", "B_merge_occ_s0"), ("新 occ圖 只有MALIS s0", "A_grouping", "B_merge_occmalisOnly")] + \
        [(f"新 occ圖 BCE+MALIS s{s}", "A_grouping", k) for s, k in ((0, "B_merge_occmalisBCE"), (1, "B_merge_occmalisBCEs1"), (2, "B_merge_occmalisBCEs2"))]
for g in ("stkb", "occb", "nb"):
    for nm, a, b in pairs:
        A_ = {(r["scene"], r["obj_id"]): r for r in REC[a] if r["group"] == g}; B_ = {(r["scene"], r["obj_id"]): r for r in REC[b] if r["group"] == g}
        d = np.array([float(B_[k]["leak_pct"]) - float(A_[k]["leak_pct"]) for k in A_ if A_[k]["leak_pct"] != "" and B_[k]["leak_pct"] != ""])
        up = d[d > 1e-9]
        L.append(f"| {nm} | {g} | {len(d)} | {len(up)} | {int((np.abs(d)<=1e-9).sum())} | {int((d<-1e-9).sum())} | {(np.median(up) if up.size else 0):.3f} | {int((d>0.2).sum())} |")
(H / "RESULT_stage_report_mvssurf.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
