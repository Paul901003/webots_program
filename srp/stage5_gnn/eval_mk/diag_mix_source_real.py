#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_mix_source_real.py — (由 diag_mix_source.py 複製,原檔不改)混入 voxel 再依 GT 網格實體分:真實(在 GT 物體網格內)或鬼影(不在任何網格內)。
合併後實例裡「混到別的物體」的 voxel,是語意分群就混了,還是 GNN 把別物體的群併進來。
★ 新檔(2026-11-28,使用者:「是模型判出來要合併還是語意分群就錯了?」)。唯讀;寫本目錄 RESULT_mix_source.md。
只看有群號的表面 voxel(長框前;長框只加新 voxel、不改原 voxel,所以這部分長框前後相同),GT = srp_hull_gtbboxgrow_am1 標籤 1..N。
實例的物體 = 其 voxel 多數決;混入 voxel = 實例裡 GT ≠ 實例物體者。來源:
  語意群就混 = 該 voxel 的 GT ≠ 它所屬語意群的多數決物體(群本身不純);
  GNN 併錯   = 該 voxel 的 GT = 所屬群的多數決物體,但那個群的物體 ≠ 實例物體(整個群被併進別物體的實例)。
混合實例 = 含有「多數決物體 ≠ 實例物體」之群的實例(= GNN 併進了別物體的群)。
"""
import json, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "srp" / "stage2_instances")); import eval_mesh as EM   # noqa: E402
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"
P = {"c4": ({"stkb": "srp_hull_divB_t101_c4pbnlr1e490", "occb": "srp_hull_divB_t101_occbc4pbnlr1e490", "nb": "srp_hull_divB_t101_nbc4pbnlr1e490"},
            {g: f"srp_hull_semcluster_reNNfpSd_am1_{g}" for g in ("stkb", "occb", "nb")}),
     "v4 5層": ({g: f"srp_hull_divB_t101_v4L5p9_{g}" for g in ("stkb", "occb", "nb")},
               {g: f"srp_hull_semclusterMKks_r640f16_am1_{g}" for g in ("stkb", "occb", "nb")})}
A = defaultdict(lambda: defaultdict(int))
SCN = (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split()
if LIMIT: SCN = SCN[::max(1, len(SCN) // LIMIT)][:LIMIT]
for sc in SCN:
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); N = len(json.loads(str(gz["build_meta"]))["labelmap"]); gl = gz["labels"]
    hz = np.load(EV / "srp_hull_mv2_v12_am1" / sc / "hull.npz"); lm = json.loads(str(gz["build_meta"]))["labelmap"]
    sol = EM.solid_mesh_occ(sc, hz["grid_min"], float(hz["voxel_size"]), hz["occupancy"].shape, use_cache=False)
    own = np.zeros(gl.shape, np.int32); anyr = np.zeros(gl.shape, bool)
    for k, nm in lm.items():
        own[sol[nm]] = int(k); anyr |= sol[nm]
    for name, (PR, BR) in P.items():
        post = np.load(EV / PR[g] / sc / "instances.npz")["labels"]; base = np.load(EV / BR[g] / sc / "instances.npz")["labels"]
        m = post > 0
        if not np.array_equal(m, base > 0): raise AssertionError(f"{sc} {name}: 合併前後有群號的 voxel 不同")
        p = post[m]; b = base[m]; t = gl[m]; ok = (t >= 1) & (t <= N)
        def maj(sel):
            tt = t[sel & ok]
            return int(np.bincount(tt).argmax()) if tt.size else 0
        gobj = {int(k): maj(b == k) for k in np.unique(b)}; iobj = {int(i): maj(p == i) for i in np.unique(p)}
        vg = np.array([gobj[int(x)] for x in b]); vi = np.array([iobj[int(x)] for x in p])
        leak = ok & (vi > 0) & (t != vi)
        inown = own[m] == t; real = anyr[m]
        for src, sel in (("語意群就混", leak & (t != vg)), ("GNN併錯", leak & (t == vg))):
            a0 = A[(name, g)]; a0[src + "_真實(在自己物體網格內)"] += int((sel & inown).sum()); a0[src + "_在別物體網格內"] += int((sel & real & ~inown).sum()); a0[src + "_鬼影"] += int((sel & ~real).sum())
        a = A[(name, g)]; a["有GT的表面voxel"] += int(ok.sum()); a["混入voxel"] += int(leak.sum())
        a["語意群就混"] += int((leak & (t != vg)).sum()); a["GNN併錯"] += int((leak & (t == vg)).sum())
        mixed = set()
        for k, o in gobj.items():
            i = int(np.unique(p[b == k])[0])
            if o and iobj[i] and o != iobj[i]: mixed.add(i)
        a["實例"] += len(iobj); a["混合實例(GNN併進別物體的群)"] += len(mixed)
cols = ["有GT的表面voxel", "混入voxel"] + [f"{a}_{b}" for a in ("語意群就混", "GNN併錯") for b in ("真實(在自己物體網格內)", "在別物體網格內", "鬼影")]
L = ["# 實例混到別物體的 voxel:來源是語意分群還是 GNN 合併\n", f"- 產生:`srp/stage5_gnn/eval_mk/diag_mix_source.py`,{datetime.now().isoformat(timespec='seconds')};{len(SCN)} 場;GT 網格實體 = eval_mesh.solid_mesh_occ(use_cache=False);只看有群號的表面 voxel(長框前後相同)。\n",
     "| 管線 | 組 | " + " | ".join(cols) + " | 混入中鬼影比例 |", "|---|---|" + "---|" * (len(cols) + 1)]
for name in P:
    for g in ("stkb", "occb", "nb"):
        a = A[(name, g)]
        L.append(f"| {name} | {g} | " + " | ".join(str(a[c]) for c in cols) + f" | {(a['語意群就混_鬼影']+a['GNN併錯_鬼影'])/max(a['混入voxel'],1):.1%} |")
(H / f"RESULT_mix_source_real{'_n'+str(LIMIT) if LIMIT else ''}.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
