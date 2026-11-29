#!/usr/bin/env python3
"""eval_edge_level.py — 邊層級:OOF 分數在 p 門檻下「判成要合併」的 precision / recall(只算 same_obj ∈ {0,1})。

★ 新檔(2026-11-27)。唯讀;寫本目錄 RESULT_edge_level.md。各模型在**自己的候選邊**上算(候選邊集合不同,不可直接比數值,另列邊數)。
  正例 = same_obj 1(該併)。precision = 判併中真的該併;recall = 該併中被判併;另列「不該併卻判併」的條數。
"""
import csv
from datetime import datetime
from pathlib import Path
H = Path(__file__).resolve().parent; S = H.parents[1] / "stage2_instances"
M = [("c4(conn3d+接觸點雲,舊上游)", [f"pair_score_c4pbnlr1e4_{g}.csv" for g in ("stkb", "occb", "nb")]),
     ("mk(conn3d+接觸點雲)", [f"pair_score_mk_pbn_lr1e4_{g}.csv" for g in ("stkb", "occb", "nb")]),
     ("v3(Voronoi+節點/邊特徵)", [f"pair_score_v3_pbn_lr1e4_{g}.csv" for g in ("stkb", "occb", "nb")]),
     ("v4(v3 拿掉節點 CLIP)", [f"pair_score_v4_pbn_lr1e4_{g}.csv" for g in ("stkb", "occb", "nb")])]
keep = set((H.parent / "scenes_mk_4350.txt").read_text().split())
L = ["# 邊層級 precision / recall(OOF)\n", f"- 產生:`srp/stage5_gnn/eval_mk/eval_edge_level.py`,{datetime.now().isoformat(timespec='seconds')};只計 scenes_mk_4350.txt 的場、same_obj ∈ {{0,1}} 的邊。",
     "- ⚠ 三個模型的候選邊集合不同(c4/mk = conn3d,v3 = Voronoi),數值不可直接比,只看各自在自己邊上的判斷品質。\n",
     "| 模型 | 組 | 邊 | 該併 | 不該併 | p | 判併 | precision | recall | 不該併卻判併 |", "|---|---|---|---|---|---|---|---|---|---|"]
for name, fs in M:
    for g, f in zip(("stkb", "occb", "nb"), fs):
        R = [r for r in csv.DictReader(open(S / f)) if r["scene"] in keep and r["same_obj"] in ("0", "1")]
        pos = sum(r["same_obj"] == "1" for r in R)
        for p in (0.5, 0.9):
            pr = [r for r in R if float(r["prob"]) > p]; tp = sum(r["same_obj"] == "1" for r in pr)
            L.append(f"| {name} | {g} | {len(R)} | {pos} | {len(R)-pos} | {p} | {len(pr)} | {tp/max(len(pr),1):.4f} | {tp/max(pos,1):.4f} | {len(pr)-tp} |")
(H / "RESULT_edge_level_v4.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
