#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""compare_pair_labels.py — 比較兩種 GNN 訓練標籤法:2D 遮罩 IoU(現行 obj_of_groups)vs 3D GT-bbox 長框多數決。

★ 新檔(2026-11-26,使用者同意)。唯讀;寫 srp/stage4_probe/RESULT_compare_pair_labels.md。
群 → 物體:
  2D = diag_nest_signal.obj_of_groups(群投影到 12 視角與 GT modal 遮罩的 IoU 加總最大;現行訓練標籤來源)
  3D = 群的表面 voxel 在 srp_hull_gtbboxgrow_am1 長框標籤中最多的物體(只計 1..N;重疊/邊界/0 不計;全無 → 無物體)
候選邊:⚠ 用「3D 6 鄰接相鄰的群對」代替現行候選邊 conn3d(conn3d = 2D 相鄰 ∧ 3D 6 鄰接膨脹相交,
  eval_merge_rules.signals:157-177);本檔的集合是 conn3d 的超集(少了 2D 相鄰條件),數量會偏多。
邊標籤 y = 兩群對到同一物體。任一群對到 GEX(兩法任一)或 3D 無物體 → 該邊不計(另列數量)。
純度 = 群表面 voxel 在長框標籤(1..N)中最多物體所佔比例。
用法:./compare_pair_labels.py <場景清單檔>
"""
import json, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy import ndimage
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; EVAL = REPO / "data" / "eval"
sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); sys.path.insert(0, str(REPO / "srp" / "io"))
import diag_nest_signal as DN   # noqa: E402
HULL = "srp_hull_mv2_v12_am1"; GT = "srp_hull_gtbboxgrow_am1"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
ROOTS = {"原本": "srp_hull_semcluster_reNNfpSd_am1_{g}", "MVS標記+保留碎塊": "srp_hull_semclusterMKks_r640_am1_{g}"}
BINS = [(0, 50, "<50"), (50, 200, "50–199"), (200, 10**9, "≥200")]
short = lambda nm: nm.split("_", 1)[-1]


def pairs6(lab):
    s = set()
    for ax in range(3):
        a = np.take(lab, range(0, lab.shape[ax] - 1), axis=ax); b = np.take(lab, range(1, lab.shape[ax]), axis=ax)
        m = (a > 0) & (b > 0) & (a != b)
        s |= set(zip(np.minimum(a[m], b[m]).tolist(), np.maximum(a[m], b[m]).tolist()))
    return s


scenes = Path(sys.argv[1]).read_text().split()
G = defaultdict(lambda: defaultdict(int)); P = defaultdict(lambda: defaultdict(int))
for sc in scenes:
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    gz = np.load(EVAL / GT / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    N = len(i2n); gl = gz["labels"].astype(np.int32)
    Z = np.load(EVAL / HULL / sc / "vis_index_12v_v2.npz"); cid2n = {int(o): str(n) for o, n in zip(Z["objs"], Z["obj_names"])}
    for ver, rt in ROOTS.items():
        root = rt.format(g=g)
        g2o, cls, _ = DN.obj_of_groups(root, HULL, sc)
        lab = np.load(EVAL / root / sc / "instances.npz")["labels"]
        info = {}
        for k in np.unique(lab[lab > 0]):
            t = gl[lab == k]; t = t[(t >= 1) & (t <= N)]
            n3 = i2n[int(np.bincount(t).argmax())] if t.size else None
            pur = float(np.bincount(t).max() / t.size) if t.size else np.nan
            n2 = cid2n[g2o[int(k)]] if g2o and int(k) in g2o else None
            info[int(k)] = (n2, n3, pur, int((lab == k).sum()))
            b = next(lbl for lo, hi, lbl in BINS if lo <= info[int(k)][3] < hi)
            a = G[(g, ver, b)]; a["群"] += 1
            if n3 is None: a["3D無物體"] += 1
            elif n2 is None: a["2D無物體"] += 1
            else: a["一致"] += n2 == n3; a["不一致"] += n2 != n3
        for x, y in pairs6(lab):
            n2x, n3x, px, _ = info[x]; n2y, n3y, py, _ = info[y]; a = P[(g, ver)]; a["邊"] += 1
            if None in (n2x, n2y, n3x, n3y) or any(short(z) in GEX for z in (n2x, n2y, n3x, n3y)):
                a["不計"] += 1; continue
            y2, y3 = n2x == n2y, n3x == n3y; a["計入"] += 1
            a["y一致"] += y2 == y3; a["2D併_3D不併"] += y2 and not y3; a["2D不併_3D併"] += (not y2) and y3
            mixed = min(px, py) < 1.0; a["含混群(純度<1)"] += mixed; a["含嚴重混群(純度<0.8)"] += min(px, py) < 0.8
            a["含混群且y不一致"] += mixed and y2 != y3
L = ["# 兩種訓練標籤法比較:2D 遮罩 IoU vs 3D GT-bbox 多數決\n",
     f"- 產生:`srp/stage4_probe/compare_pair_labels.py`,{datetime.now().isoformat(timespec='seconds')};{len(scenes)} 場(每類前 20)。",
     f"- hull `{HULL}`;長框真值 `{GT}`;2D = `diag_nest_signal.obj_of_groups`(現行)。",
     "- ⚠ 候選邊用「3D 6 鄰接相鄰群對」,是現行 conn3d 的超集(少 2D 相鄰條件),邊數偏多。GEX 與無物體的邊不計。\n",
     "## 1. 群:兩法是否對到同一物體(依群大小)\n",
     "| 組 | 版本 | 群大小(voxel) | 群數 | 一致 | 不一致 | 不一致比例 | 3D 無物體 | 2D 無物體 |", "|---|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    for ver in ROOTS:
        for _, _, b in BINS:
            a = G[(g, ver, b)]; d = a["一致"] + a["不一致"]
            L.append(f"| {g} | {ver} | {b} | {a['群']} | {a['一致']} | {a['不一致']} | {a['不一致']/max(d,1):.3f} | {a['3D無物體']} | {a['2D無物體']} |")
L += ["\n## 2. 邊:「要不要合併」標籤是否一致\n",
      "| 組 | 版本 | 邊 | 不計 | 計入 | y 一致 | 2D 併/3D 不併 | 2D 不併/3D 併 | 不一致比例 | 含混群(純度<1) | 含嚴重混群(<0.8) | 含混群且 y 不一致 |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    for ver in ROOTS:
        a = P[(g, ver)]; c = max(a["計入"], 1)
        L.append(f"| {g} | {ver} | {a['邊']} | {a['不計']} | {a['計入']} | {a['y一致']} | {a['2D併_3D不併']} | {a['2D不併_3D併']} | "
                 f"{1-a['y一致']/c:.3f} | {a['含混群(純度<1)']} | {a['含嚴重混群(純度<0.8)']} | {a['含混群且y不一致']} |")
(HERE / "RESULT_compare_pair_labels.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
