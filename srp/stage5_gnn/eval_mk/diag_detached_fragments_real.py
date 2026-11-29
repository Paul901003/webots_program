#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_detached_fragments_real.py — occb/nb 中與主體 hull 不相連的獨立小塊碎片:真實物體還是鬼影(用 GT 網格實體判斷)。

★ 新檔(2026-11-27,使用者:「用 GT 網格分這些小塊是真實還是鬼影」)。唯讀;寫本目錄 RESULT_detached_fragments_real.md。
碎片定義同 diag_fragment_hops.py(v3 合併後同物體非最大實例;物體 = GT 長框多數決);
「獨立小塊」= 碎片所在的 hull occupancy 26 連通塊,與該物體主體大群(voxel 最多的合併前群)所在連通塊不同。
真實 = 在任一 GT 網格實體內(eval_mesh.solid_mesh_occ, use_cache=False;取樣無固定種子,邊界 voxel 可差 1–2);鬼影 = 不在任何實體內。
兩個範圍:碎片本身的 voxel(有群號的表面 voxel)、碎片所在那一整塊 hull(含內部)。
"""
import json, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy import ndimage
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"
sys.path.insert(0, str(R / "srp" / "stage2_instances")); import eval_mesh as EM   # noqa: E402
ST = ndimage.generate_binary_structure(3, 3)
rows = []
for sc in (R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split():
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    if g == "stkb": continue
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    post = np.load(EV / f"srp_hull_divB_t101_v3p9_{g}" / sc / "instances.npz")["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gl = gz["labels"]
    iobj = {}
    for k in np.unique(post[post > 0]):
        t = gl[post == k]; t = t[(t >= 1) & (t <= N)]
        if t.size: iobj[int(k)] = int(np.bincount(t).argmax())
    byo = defaultdict(list)
    for k, o in iobj.items(): byo[o].append(k)
    if all(len(v) < 2 for v in byo.values()): continue
    hz = np.load(EV / "srp_hull_mv2_v12_am1" / sc / "hull.npz"); occ = hz["occupancy"].astype(bool)
    co, _ = ndimage.label(occ, ST)
    todo = []
    for o, L in byo.items():
        if len(L) < 2: continue
        L.sort(key=lambda k: -int((post == k).sum()))
        bs = [int(b) for b in np.unique(base[(gl == o) & (base > 0)])]
        big = max(bs, key=lambda b: int((base == b).sum()))
        ob = set(np.unique(co[base == big]).tolist())
        for k in L[1:]:
            m = post == k; of = set(np.unique(co[m]).tolist())
            if not (of & ob): todo.append((o, k, m, of))
    if not todo: continue
    solid = np.zeros(occ.shape, bool)
    for x in EM.solid_mesh_occ(sc, hz["grid_min"], float(hz["voxel_size"]), occ.shape, use_cache=False).values(): solid |= x
    for o, k, m, of in todo:
        piece = np.isin(co, list(of))
        rows.append(dict(g=g, scene=sc, obj=i2n[o], frag_vox=int(m.sum()), frag_real=int((m & solid).sum()),
                         piece_vox=int(piece.sum()), piece_real=int((piece & solid).sum())))
L = ["# 與主體 hull 不相連的獨立小塊碎片:真實還是鬼影\n", f"- 產生:`srp/stage5_gnn/eval_mk/diag_detached_fragments_real.py`,{datetime.now().isoformat(timespec='seconds')};occb、nb(stkb 另計)。",
     "- 真實 = 在 GT 網格實體內;鬼影 = 不在任何實體內。\n",
     "| 組 | 小塊數 | 碎片 voxel | 其中真實 | 真實比例 | 全為真實的小塊 | 全為鬼影的小塊 | 真實鬼影混合 | 整塊 hull voxel(含內部) | 其中真實 | 真實比例 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for g in ("occb", "nb"):
    S = [r for r in rows if r["g"] == g]
    if not S: continue
    fv = sum(r["frag_vox"] for r in S); fr = sum(r["frag_real"] for r in S); pv = sum(r["piece_vox"] for r in S); pr = sum(r["piece_real"] for r in S)
    allr = sum(r["frag_real"] == r["frag_vox"] for r in S); allg = sum(r["frag_real"] == 0 for r in S)
    L.append(f"| {g} | {len(S)} | {fv} | {fr} | {fr/fv:.3f} | {allr} | {allg} | {len(S)-allr-allg} | {pv} | {pr} | {pr/pv:.3f} |")
L += ["\n| 組 | 場景 | 物體 | 碎片 voxel | 真實 | 整塊 hull voxel | 真實 |", "|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['g']} | {r['scene']} | {r['obj']} | {r['frag_vox']} | {r['frag_real']} | {r['piece_vox']} | {r['piece_real']} |")
(H / "RESULT_detached_fragments_real.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L[:7]))
