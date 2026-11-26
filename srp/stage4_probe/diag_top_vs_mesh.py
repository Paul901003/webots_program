#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_top_vs_mesh.py — 代表群上緣/下緣 對 GT 網格真實頂面/底面(取代對長框真值的比較,後者含鬼影)。

★ 新檔(2026-11-26,使用者確認)。唯讀;寫 srp/stage4_probe/RESULT_top_vs_mesh.md。
真值頂/底 = eval_geom3d.mesh_world 擺好的 GT 網格頂點最高/最低 z(只讀 annotations 位姿 + CAD,不碰預測)。
預測上緣 = 代表群(以該物體為多數、voxel 最多的群;多數物體以長框真值表面標籤判定)最高 voxel 的**上表面** z
  = grid_min_z + (最高層 + 1) × voxel_size(同 arm diag_surface_labels_all.py);預測下緣 = 最低 voxel 的下表面 z。
另記:代表群最高那一層的 voxel 是否落在 GT 網格實體內(eval_mesh.solid_mesh_occ)→ 判斷頂端是真實還是鬼影。
用法:./diag_top_vs_mesh.py <場景清單檔>
"""
import json, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import stack_leak_nosep as SL, eval_geom3d as EG, eval_mesh as EM   # noqa: E402
EVAL = REPO / "data" / "eval"
ROOTS = {"原本": "srp_hull_semcluster_reNNfpSd_am1_{g}", "新版": "srp_hull_semcluster_mvsmark0_r640_am1_{g}"}
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
A = defaultdict(lambda: dict(obj=0, missed=0, dtop=[], dbot=[], topghost=0, topn=0))
for sc in Path(sys.argv[1]).read_text().split():
    m = re.match(r"([a-z]+)(\d)_", sc); g, n = m.group(1), m.group(2)
    gz = np.load(EVAL / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}; N = len(i2n)
    hz = np.load(EVAL / "srp_hull_mv2_v12_am1" / sc / "hull.npz"); surf = hz["surface"].astype(bool) & hz["occupancy"].astype(bool)
    gm = hz["grid_min"].astype(float); vs = float(hz["voxel_size"])
    gt = gz["labels"].astype(np.int32).copy(); gt[~surf] = 0; gt[(gt == N + 1) | (gt == N + 2)] = 0
    mw = EG.mesh_world(sc)
    solid = EM.solid_mesh_occ(sc, hz["grid_min"], vs, surf.shape, use_cache=False)
    for k, rt in ROOTS.items():
        lab = np.load(EVAL / rt.format(g=g) / sc / "instances.npz")["labels"]; st = SL.label_stats(gt, lab, i2n)
        for o, name in i2n.items():
            if name.split("_", 1)[-1] in GEX:
                continue
            if name not in mw:
                raise KeyError(f"{sc}: 無網格 {name}")
            a = A[(g, n, k)]; a["obj"] += 1
            gs = [i for i, d in st["dom"].items() if d == o]
            if not gs:
                a["missed"] += 1; continue
            rep = max(gs, key=lambda i: int((lab == i).sum())); idx = np.argwhere(lab == rep)
            ztop = gm[2] + (idx[:, 2].max() + 1) * vs; zbot = gm[2] + idx[:, 2].min() * vs
            V = np.asarray(mw[name].vertices); a["dtop"].append(ztop - V[:, 2].max()); a["dbot"].append(zbot - V[:, 2].min())
            top_layer = idx[idx[:, 2] == idx[:, 2].max()]; so = solid.get(name)
            a["topn"] += 1; a["topghost"] += int(so is None or not so[tuple(top_layer.T)].any())
L = ["# 代表群上緣/下緣 對 GT 網格真實頂面/底面\n",
     f"- 產生:`srp/stage4_probe/diag_top_vs_mesh.py`,{datetime.now().isoformat(timespec='seconds')};場景清單同 RESULT_mvsmark_by_category.md(240 場)。",
     "- 真值 = GT 網格(annotations 位姿 + CAD)頂點最高/最低 z;預測上緣 = 代表群最高 voxel 上表面、下緣 = 最低 voxel 下表面(同 arm 算法)。",
     "- 「頂端是鬼影」= 代表群最高那一層的 voxel 全部不在該物體 GT 實體內。正值 = 預測比真實高。GEX 不計;沒找到的物體不計誤差。\n",
     "| 類別 | 物體數 | 版本 | GT 物體 | 沒找到 | 上緣 − 真實頂面 中位 | p10 | p90 | 下緣 − 真實底面 中位 | p10 | p90 | 頂端是鬼影的物體比例 |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    for n in "3456":
        for k in ROOTS:
            a = A[(g, n, k)]; t = np.array(a["dtop"]) * 1000; b = np.array(a["dbot"]) * 1000
            L.append(f"| {g} | {n} | {k} | {a['obj']} | {a['missed']} | {np.median(t):+.1f} | {np.percentile(t,10):+.1f} | {np.percentile(t,90):+.1f} | "
                     f"{np.median(b):+.1f} | {np.percentile(b,10):+.1f} | {np.percentile(b,90):+.1f} | {a['topghost']/max(a['topn'],1):.3f} |")
(HERE / "RESULT_top_vs_mesh.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L[4:]))
