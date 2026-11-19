#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_sg_pred_v6a.py — 預測場景圖：on＝填實心＋on_rule_v6a、前後左右＝sg_dir_sv（SceneVerse 式）（TASK_SPEC.md §16.9，使用者 2026-11-17 確認）。
由 build_sg_pred_v5.py 複製後改 on 規則與方向規則；build_sg_pred_v5.py 不改。
輸入：sg_pred_common.INST_ROOTS/<scene>/instances.npz（表面標籤）＋ srp_hull_mv2_v12_am1/<scene>/hull.npz（佔據）。
做法：(1) 斷言同 build_sg_pred.py（網格一致、instances meta＝merge_gbm_guard.py/0.9/1.01/oof）；
  (2) 填實心＝on_rule_v5_solid.fill（hull 佔據內無標籤體素繼承最近有標籤體素）；
  (3) 節點＝每個實例（含碎片），依 label 排序給 O 編號，name=None；n_vox＝原表面體素數、n_vox_solid＝填實心後體素數；
      質心＝**填實心後**體素中心平均（GT 版是實心 mesh 佔據的質心，取同一種表示），四捨五入 0.1 mm；
  (4) on＝on_rule_v6.on_v6a（填實心後的佔據）；前後左右＝sg_dir_sv.directions（桌面層＝不是任何預測 on 的上方者；每對一個方向；無死區）。blocks_access 不算。
輸出：data/eval/llm_label_sg_pred_gnl390_v6a/<scene>/scene_graph.json（已存在 raise）。用法：build_sg_pred_v6a.py <scene ...> | --all
"""
import datetime
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import sg_pred_common as C        # noqa: E402
import on_rule_v6 as R6           # noqa: E402
import sg_dir_sv as D             # noqa: E402
import on_rule_v5_solid as S5     # noqa: E402

OUT_ROOT = "llm_label_sg_pred_gnl390_v6a"


def run_scene(sc, sub):
    out = C.EVAL / OUT_ROOT / sc
    if out.exists():
        raise FileExistsError(out)
    ir = C.INST_ROOTS[sub]
    z = np.load(C.EVAL / ir / sc / "instances.npz")
    h = np.load(C.EVAL / C.HULL_ROOT / sc / "hull.npz")
    labels, gm, vs = z["labels"], z["grid_min"], float(z["voxel_size"])
    occ = h["occupancy"].astype(bool)
    if labels.shape != occ.shape or not np.array_equal(gm, h["grid_min"]) or vs != float(h["voxel_size"]) or (labels > 0)[~occ].any():
        raise RuntimeError(f"{sc}: 實例網格與 hull 不符")
    im = json.loads((C.EVAL / ir / sc / "instances.json").read_text())["meta"]
    if (im["script"], im["prob_thr"], im["theta"], im["oof"]) != ("merge_gbm_guard.py", 0.9, 1.01, True):
        raise RuntimeError(f"{sc}: instances meta 不符 {im}")
    ks = [int(k) for k in np.unique(labels) if k > 0]
    solid = S5.fill(labels, occ)
    if [int(k) for k in np.unique(solid) if k > 0] != ks:
        raise RuntimeError(f"{sc}: 填實心後實例集合改變")
    occs, nodes = {}, []
    for i, k in enumerate(ks):
        o = solid == k; occs[i] = o
        c = (gm + (np.array(np.nonzero(o)).T + 0.5) * vs).mean(0)
        nodes.append(dict(id=i, name=None, label=k, n_vox=int((labels == k).sum()), n_vox_solid=int(o.sum()), centroid_m=[round(float(x), 4) for x in c]))
    N = len(ks)
    on = np.zeros((N, N), int)
    for x, y, _ in R6.on_v6a(occs, gm, vs):
        on[x, y] = 1
    fb, lr, table = D.directions([n["centroid_m"] for n in nodes], on)
    out.mkdir(parents=True)
    res = dict(scene=sc, nodes=nodes, on=on.tolist(), front_back=fb.tolist(), left_right=lr.tolist(), blocks_access=None,
               legend=dict(D.LEGEND, name="None：預測節點無名稱，規劃時依題目命名"),
               build_meta=dict(script="llm_label/experiments/task_design_20261115/build_sg_pred_v6a.py",
                               built=datetime.datetime.now().isoformat(timespec="seconds"), instances=f"data/eval/{ir}/{sc}/instances.npz",
                               instances_meta=im, subset=sub, grid_hull=C.HULL_ROOT, solid_fill=S5.PREP, on_rule=R6.RULE_A, directions="sg_dir_sv.directions（SceneVerse 式）", table_level=table,
                               centroid="填實心後實例體素中心平均", blocks_access="不算（TASK_SPEC §12 #1）"))
    (out / "scene_graph.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def main(argv):
    allsc = C.scenes()
    scs = sorted(allsc) if argv == ["--all"] else argv
    bad = [s for s in scs if s not in allsc]
    if bad or not scs:
        raise ValueError(f"不在平衡資料集或為空：{bad}")
    for sc in scs:
        t0 = time.perf_counter(); r = run_scene(sc, allsc[sc]); gc.collect()
        print(f"{sc}: nodes={len(r['nodes'])} on={sum(map(sum, r['on']))} t={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
