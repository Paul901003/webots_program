#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_leak_detail.py — 混群逐物體細看:洩漏分布、最嚴重物體、洩漏 voxel 是真實還是鬼影。

★ 新檔(2026-11-26,使用者同意)。唯讀;寫 srp/stage4_probe/RESULT_leak_detail.md 與 leak_detail_objects.csv。
範圍:可見表面 voxel(srp_voxel_clipidx_am1 中 12 視角至少一次最前且有有效特徵);真值 = srp_hull_gtbboxgrow_am1(重疊/邊界當 0)。
洩漏(同 stack_leak_nosep.label_stats):物體 o 的可見 voxel 被分到「主要物體是別人」的群 → 算進 leak_by_obj[別人]。
真實/鬼影:洩漏 voxel 是否在 o 的 GT 網格實體內(eval_mesh.solid_mesh_occ, use_cache=False;取樣無種子,邊界可差 1–2)。
  ⚠ 長框標籤本來就把 o 框內的鬼影算給 o(使用者設計),所以「o 的鬼影被分到別人的群」也算洩漏。
GEX 物體不計。逐場斷言:本檔算的洩漏數 == label_stats 的 leak。
用法:./eval_leak_detail.py <場景清單檔>
"""
import csv, json, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; EVAL = REPO / "data" / "eval"
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import stack_leak_nosep as SL   # noqa: E402
import eval_mesh as EM          # noqa: E402
HULL = "srp_hull_mv2_v12_am1"; GT = "srp_hull_gtbboxgrow_am1"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
ROOTS = {"原本": "srp_hull_semcluster_reNNfpSd_am1_{g}", "MVS標記": "srp_hull_semcluster_mvsmark0_r640_am1_{g}",
         "MVS標記+保留碎塊": "srp_hull_semclusterMKks_r640_am1_{g}"}

scenes = Path(sys.argv[1]).read_text().split(); rows = []
for sc in scenes:
    m = re.match(r"([a-z]+)(\d)_", sc); g, n = m.group(1), m.group(2)
    gz = np.load(EVAL / GT / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gex = {k for k, v in i2n.items() if v.split("_", 1)[-1] in GEX}
    hz = np.load(EVAL / HULL / sc / "hull.npz"); vox = np.array(np.nonzero(hz["surface"])).T
    cz = np.load(EVAL / "srp_voxel_clipidx_am1" / sc / "clipidx.npz")
    if int(cz["n_surf"]) != len(vox):
        raise ValueError(f"{sc}: clipidx 不符")
    vis = np.zeros(hz["surface"].shape, bool); vis[tuple(vox[np.unique(cz["e_p"][(cz["e_first"] > 0) & cz["e_feat_ok"]])].T)] = True
    gt = gz["labels"].astype(np.int32).copy(); gt[~vis] = 0; gt[(gt == N + 1) | (gt == N + 2)] = 0
    solid = EM.solid_mesh_occ(sc, hz["grid_min"], float(hz["voxel_size"]), gt.shape, use_cache=False)
    n2solid = {k: v for k, v in solid.items()}
    for ver, rt in ROOTS.items():
        lab = np.load(EVAL / rt.format(g=g) / sc / "instances.npz")["labels"]
        st = SL.label_stats(gt, lab, i2n); dom = st["dom"]
        for o, p in st["per"].items():
            if o in gex:
                continue
            nm = i2n[o]; so = n2solid.get(nm)
            if so is None:
                raise KeyError(f"{sc}: 找不到 {nm} 的 GT 實體")
            vo = gt == o
            lk = vo & (lab > 0) & np.isin(lab, [i for i, d in dom.items() if d != o])
            if int(lk.sum()) != p["leak"]:
                raise AssertionError(f"{sc} {ver} {nm}: 洩漏數 {int(lk.sum())} != label_stats {p['leak']}")
            to = max(p["leak_by_obj"].items(), key=lambda kv: kv[1]) if p["leak_by_obj"] else (0, 0)
            rows.append(dict(scene=sc, group=g, n=n, version=ver, obj=nm, tot=p["tot"], leak=p["leak"],
                             leak_frac=round(p["leak"] / max(p["tot"], 1), 4), leak_real=int((lk & so).sum()),
                             leak_ghost=int((lk & ~so).sum()), main_leak_to=i2n.get(to[0], "") if to[0] else "", main_leak_n=to[1]))
with open(HERE / "leak_detail_objects.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
L = ["# 混群逐物體細看(可見表面 voxel;合併前)\n",
     f"- 產生:`srp/stage4_probe/eval_leak_detail.py`,{datetime.now().isoformat(timespec='seconds')};{len(scenes)} 場(每類前 20);逐物體明細 `leak_detail_objects.csv`。",
     f"- 同 hull `{HULL}`、同真值 `{GT}`;洩漏定義同 stack_leak_nosep.label_stats(逐場斷言相符)。真實/鬼影 = 是否在該物體 GT 網格實體內。",
     "\n> ⚠ GEX 物體不計。長框標籤把框內鬼影算給該物體,所以「物體的鬼影被分到別人群」也算洩漏。\n",
     "## 1. 每物體洩漏比例分布\n",
     "| 類別 | 物體數 | 版本 | 物體 | 洩漏>0 的物體 | 中位 | p90 | 最大 | >0.1 的物體 | >0.3 的物體 | 洩漏 voxel 合計 | 其中真實 | 其中鬼影 |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
key = lambda r: (r["group"], r["n"])
cats = sorted({key(r) for r in rows}, key=lambda x: ({"stkb": 0, "occb": 1, "nb": 2}[x[0]], x[1]))
for c in cats:
    for ver in ROOTS:
        R = [r for r in rows if key(r) == c and r["version"] == ver]; f = np.array([r["leak_frac"] for r in R])
        L.append(f"| {c[0]} | {c[1]} | {ver} | {len(R)} | {(f > 0).sum()} | {np.median(f):.3f} | {np.percentile(f, 90):.3f} | {f.max():.3f} | "
                 f"{(f > 0.1).sum()} | {(f > 0.3).sum()} | {sum(r['leak'] for r in R)} | {sum(r['leak_real'] for r in R)} | {sum(r['leak_ghost'] for r in R)} |")
L += ["\n## 2. 洩漏最嚴重的 10 個物體(每版本)\n"]
for ver in ROOTS:
    L += [f"\n### {ver}\n", "| 場景 | 物體 | 可見 voxel | 洩漏 | 洩漏比例 | 真實 | 鬼影 | 主要漏進誰的群 | 漏進該群 voxel |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted([r for r in rows if r["version"] == ver], key=lambda r: -r["leak_frac"])[:10]:
        L.append(f"| {r['scene']} | {r['obj']} | {r['tot']} | {r['leak']} | {r['leak_frac']:.3f} | {r['leak_real']} | {r['leak_ghost']} | {r['main_leak_to']} | {r['main_leak_n']} |")
(HERE / "RESULT_leak_detail.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
