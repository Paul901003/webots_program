#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_mix_mesh_stage.py — 真實物體混在一起:是進網路前(語意群就混)還是進網路後(GNN 併錯)?真值 = GT 網格(不用長框標籤)。

★ 新檔(2026-11-28,使用者同意規格)。唯讀;寫本目錄 RESULT_mix_mesh_stage.md。
真值:data/eval/srp_hull_meshowner_am1(build_mesh_owner.py):0 = 鬼影、1..N = 該物體網格實體內、N+1 = 同時在 ≥2 物體內(接觸面)。
範圍:有群號的表面 voxel(長框只加新 voxel、不改原 voxel,所以長框前後相同)。
分類(群或實例,依其 voxel 的 owner):純單一物體 / 單一物體+鬼影 / ≥2 物體真實 / 全鬼影或只有接觸面。
主物體 = 該群或實例中真實 voxel(1..N)最多的物體;次要真實 voxel = 真實但不屬主物體者。
實例的次要真實 voxel 來源:語意群就混 = 該 voxel 不屬於它所在「群」的主物體(群本身混,網路前);
  GNN 併錯 = 屬於所在群的主物體,但那群的主物體 ≠ 實例主物體(乾淨的群被併進別物體實例,網路後)。
"""
import json, re
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"
P = {"c4": ({"stkb": "srp_hull_divB_t101_c4pbnlr1e490", "occb": "srp_hull_divB_t101_occbc4pbnlr1e490", "nb": "srp_hull_divB_t101_nbc4pbnlr1e490"},
            {g: f"srp_hull_semcluster_reNNfpSd_am1_{g}" for g in ("stkb", "occb", "nb")}),
     "v4 5層": ({g: f"srp_hull_divB_t101_v4L5p9_{g}" for g in ("stkb", "occb", "nb")},
               {g: f"srp_hull_semclusterMKks_r640f16_am1_{g}" for g in ("stkb", "occb", "nb")})}
CL = ["純單一物體", "單一物體+鬼影", "≥2物體真實", "全鬼影/只有接觸面"]
A = defaultdict(Counter)


def classify(ow, N):
    real = ow[(ow >= 1) & (ow <= N)]
    objs = np.unique(real)
    if objs.size == 0: return "全鬼影/只有接觸面", 0, 0
    main = int(np.bincount(real).argmax())
    if objs.size >= 2: c = "≥2物體真實"
    elif (ow == 0).any(): c = "單一物體+鬼影"
    else: c = "純單一物體"
    return c, main, int((real != main).sum())


for sc in (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split():
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    oz = np.load(EV / "srp_hull_meshowner_am1" / sc / "owner.npz"); owner = oz["owner"]; N = len(json.loads(str(oz["build_meta"]))["labelmap"])
    for name, (PR, BR) in P.items():
        post = np.load(EV / PR[g] / sc / "instances.npz")["labels"]; base = np.load(EV / BR[g] / sc / "instances.npz")["labels"]
        m = base > 0
        if not np.array_equal(m, post > 0): raise AssertionError(f"{sc} {name}: 合併前後有群號 voxel 不同")
        o = owner[m]; b = base[m]; p = post[m]
        if (o < 0).any(): raise AssertionError(f"{sc} {name}: 有群號 voxel 不在 occupancy")
        a = A[(name, g)]
        a["表面voxel"] += int(o.size); a["鬼影voxel"] += int((o == 0).sum()); a["接觸面voxel"] += int((o == N + 1).sum()); a["真實voxel"] += int(((o >= 1) & (o <= N)).sum())
        gmain = {}
        for k in np.unique(b):
            c, mn, minor = classify(o[b == k], N); gmain[int(k)] = mn
            a["群:" + c] += 1; a["群次要真實voxel"] += minor
        vg = np.array([gmain[int(x)] for x in b])
        for i in np.unique(p):
            sel = p == i; c, mn, minor = classify(o[sel], N)
            a["實例:" + c] += 1
            if c == "≥2物體真實":
                oo = o[sel]; gg = vg[sel]; real = (oo >= 1) & (oo <= N); minr = real & (oo != mn)
                inh = int((minr & (oo != gg)).sum()); net = int((minr & (oo == gg)).sum())
                a["實例次要真實voxel"] += inh + net; a["次要:語意群就混"] += inh; a["次要:GNN併錯"] += net
                a["混合實例:" + ("只有語意群就混" if net == 0 else ("只有GNN併錯" if inh == 0 else "兩者都有"))] += 1
L = ["# 真實物體混在一起:進網路前還是進網路後(真值 = GT 網格)\n",
     f"- 產生:`srp/stage5_gnn/eval_mk/diag_mix_mesh_stage.py`,{datetime.now().isoformat(timespec='seconds')};4,350 場;真值 `srp_hull_meshowner_am1`;只看有群號的表面 voxel。",
     "- ≥2物體真實 = 含 ≥2 個物體的網格內 voxel(1 個也算);次要真實 voxel = 不屬該群/實例主物體的真實 voxel(量混的程度)。\n",
     "## 1. voxel 組成\n", "| 管線 | 組 | 表面voxel | 真實 | 鬼影 | 接觸面 |", "|---|---|---|---|---|---|"]
for name in P:
    for g in ("stkb", "occb", "nb"):
        a = A[(name, g)]; L.append(f"| {name} | {g} | {a['表面voxel']} | {a['真實voxel']} | {a['鬼影voxel']}({a['鬼影voxel']/a['表面voxel']:.1%}) | {a['接觸面voxel']} |")
L += ["\n## 2. 進網路前:語意群\n", "| 管線 | 組 | " + " | ".join(CL) + " | 群內次要真實voxel |", "|---|---|" + "---|" * (len(CL) + 1)]
for name in P:
    for g in ("stkb", "occb", "nb"):
        a = A[(name, g)]; L.append(f"| {name} | {g} | " + " | ".join(str(a['群:' + c]) for c in CL) + f" | {a['群次要真實voxel']} |")
MC = ["只有語意群就混", "只有GNN併錯", "兩者都有"]
L += ["\n## 3. 進網路後:實例\n", "| 管線 | 組 | " + " | ".join(CL) + " | " + " | ".join("混合實例:" + c for c in MC) + " | 實例次要真實voxel | 其中語意群就混 | 其中GNN併錯 |",
      "|---|---|" + "---|" * (len(CL) + len(MC) + 3)]
for name in P:
    for g in ("stkb", "occb", "nb"):
        a = A[(name, g)]; t = max(a["實例次要真實voxel"], 1)
        L.append(f"| {name} | {g} | " + " | ".join(str(a['實例:' + c]) for c in CL) + " | " + " | ".join(str(a['混合實例:' + c]) for c in MC) +
                 f" | {a['實例次要真實voxel']} | {a['次要:語意群就混']}({a['次要:語意群就混']/t:.1%}) | {a['次要:GNN併錯']}({a['次要:GNN併錯']/t:.1%}) |")
(H / "RESULT_mix_mesh_stage.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
