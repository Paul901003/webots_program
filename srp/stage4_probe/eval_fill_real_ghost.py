#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_fill_real_ghost.py — fill_unlabeled_samegroup.py 補上群號的 voxel:真實還是鬼影、補對物體還是補錯物體。

★ 新檔(2026-11-26)。唯讀;寫 srp/stage4_probe/RESULT_fill_real_ghost.md。
真實 = 在 GT 網格實體內(eval_mesh.solid_mesh_occ, use_cache=False;取樣無種子,邊界可差 1–2 voxel);鬼影 = 不在任何 GT 實體內。
補對 = 該 voxel 的 GT-bbox 長框標籤(srp_hull_gtbboxgrow_am1)== 它被併入實例的主要物體(實例在長框標籤中最多的物體,只計 1..N);
補錯 = 長框標籤是另一個物體;其他 = 長框標籤為 0/重疊/邊界。GEX 不另排除(這裡量的是 voxel 去向,不是物體分數)。
用法:./eval_fill_real_ghost.py <場景清單檔>
"""
import json, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; EVAL = REPO / "data" / "eval"
sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); import eval_mesh as EM  # noqa: E402
FILL = "srp_hull_semclusterMKks_r640_am1Fill"; GT = "srp_hull_gtbboxgrow_am1"; HULL = "srp_hull_mv2_v12_am1"
scenes = Path(sys.argv[1]).read_text().split(); A = defaultdict(lambda: defaultdict(int))
for sc in scenes:
    m = re.match(r"([a-z]+)(\d)_", sc); g, n = m.group(1), m.group(2)
    z = np.load(EVAL / f"{FILL}_{g}" / sc / "instances.npz"); lab = z["labels"]; fm = z["fill_mask"]
    gz = np.load(EVAL / GT / sc / "instances.npz"); gl = gz["labels"]; N = len(json.loads(str(gz["build_meta"]))["labelmap"])
    hz = np.load(EVAL / HULL / sc / "hull.npz")
    solid = np.zeros(lab.shape, bool)
    for x in EM.solid_mesh_occ(sc, hz["grid_min"], float(hz["voxel_size"]), lab.shape, use_cache=False).values(): solid |= x
    dom = {}
    for i in np.unique(lab[(lab > 0) & ~fm]):
        t = gl[(lab == i) & ~fm]; t = t[(t >= 1) & (t <= N)]
        dom[int(i)] = int(np.bincount(t).argmax()) if t.size else 0
    a = A[(g, n)]; a["場"] += 1; a["補上"] += int(fm.sum()); a["真實"] += int((fm & solid).sum()); a["鬼影"] += int((fm & ~solid).sum())
    ii = np.argwhere(fm)
    for p in ii:
        t = int(gl[tuple(p)]); d = dom.get(int(lab[tuple(p)]), 0)
        k = "補對" if (1 <= t <= N and t == d) else ("補錯" if 1 <= t <= N else "長框無物體")
        a[k] += 1; a[k + ("_真實" if solid[tuple(p)] else "_鬼影")] += 1
assert sum(a["場"] for a in A.values()) == len(scenes)
cats = sorted(A, key=lambda x: ({"stkb": 0, "occb": 1, "nb": 2}[x[0]], x[1]))
L = ["# 補群號的 voxel:真實/鬼影、補對/補錯\n",
     f"- 產生:`srp/stage4_probe/eval_fill_real_ghost.py`,{datetime.now().isoformat(timespec='seconds')};{len(scenes)} 場(每類前 20)。",
     f"- 補群號 root `{FILL}_*`;真實 = GT 網格實體內;補對/補錯依長框標籤 `{GT}` 與實例主要物體比。\n",
     "| 類別 | 物體數 | 場數 | 補上 voxel | 真實 | 鬼影 | 鬼影比例 | 補對 | 補錯 | 長框無物體 | 補錯比例 | 補對中鬼影 | 補錯中鬼影 |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for g, n in cats:
    a = A[(g, n)]; t = max(a["補上"], 1)
    L.append(f"| {g} | {n} | {a['場']} | {a['補上']} | {a['真實']} | {a['鬼影']} | {a['鬼影']/t:.3f} | {a['補對']} | {a['補錯']} | {a['長框無物體']} | {a['補錯']/t:.3f} | {a['補對_鬼影']} | {a['補錯_鬼影']} |")
(HERE / "RESULT_fill_real_ghost.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
