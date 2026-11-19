#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_sg_gt_v2.py — GT 場景圖 v2（使用者 2026-11-17 確認）：on＝放置紀錄、前後左右＝sg_dir_sv（SceneVerse 式）。舊 GT 目錄皆不改。
節點＝labels/<scene>/scene_graph_gt/gt.json 的 objects_full（順序同 build_sg_stkb_world）；斷言 GT 實心佔據 >50 體素的物體集合＝objects_full。
質心＝eval_mesh.solid_mesh_occ(use_cache=False) 實心體素中心平均（網格 srp_hull_mv2_v12_am1），四捨五入 0.1 mm（同 build_sg_stkb_world）。
on＝on_flow.gt_on（stkb：stkb_scene_plan.json pairs；nb/occb：空）。blocks_access 不算（TASK_SPEC §12 #1）。
輸出：data/eval/llm_label_sg_gt_v2/<scene>/scene_graph.json（已存在 raise）。用法：build_sg_gt_v2.py <scene ...> | --all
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
sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(HERE))
import eval_mesh as EM            # noqa: E402
from labels import label_dir      # noqa: E402
import sg_pred_common as C        # noqa: E402
import on_flow as F               # noqa: E402
import sg_dir_sv as D             # noqa: E402

OUT_ROOT = "llm_label_sg_gt_v2"
MIN_VOX = 50


def run_scene(sc, sub):
    out = C.EVAL / OUT_ROOT / sc
    if out.exists():
        raise FileExistsError(out)
    objs = list(json.loads((label_dir(sc) / "scene_graph_gt" / "gt.json").read_text())["objects_full"])
    idx = {n: i for i, n in enumerate(objs)}; N = len(objs)
    h = np.load(C.EVAL / C.HULL_ROOT / sc / "hull.npz")
    gm, vs, shape = h["grid_min"], float(h["voxel_size"]), h["occupancy"].shape
    occ = EM.solid_mesh_occ(sc, gm, vs, shape, use_cache=False)
    kept = [n for n, o in occ.items() if int(o.sum()) > MIN_VOX]
    if set(kept) != set(objs):
        raise ValueError(f"{sc}: 實心佔據 >{MIN_VOX} 的物體 {sorted(kept)} != objects_full {sorted(objs)}")
    nodes = [dict(id=i, name=n, centroid_m=[round(float(x), 4) for x in (gm + (np.array(np.nonzero(occ[n])).T + 0.5) * vs).mean(0)])
             for i, n in enumerate(objs)]
    on = np.zeros((N, N), int)
    for x, y in F.gt_on(sc, sub):
        on[idx[x], idx[y]] = 1
    fb, lr, table = D.directions([n["centroid_m"] for n in nodes], on)
    out.mkdir(parents=True)
    res = dict(scene=sc, nodes=nodes, on=on.tolist(), front_back=fb.tolist(), left_right=lr.tolist(), blocks_access=None, legend=D.LEGEND,
               build_meta=dict(script="llm_label/experiments/task_design_20261115/build_sg_gt_v2.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                               subset=sub, grid_hull=C.HULL_ROOT, min_vox=MIN_VOX, centroid="solid_mesh_occ(use_cache=False) 實心體素中心平均，四捨五入 0.1 mm",
                               on="放置紀錄（on_flow.gt_on）", directions="sg_dir_sv.directions（SceneVerse 式）", table_level=table))
    (out / "scene_graph.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def main(argv):
    allsc = C.scenes()
    scs = sorted(allsc) if argv == ["--all"] else argv
    if not scs or set(scs) - set(allsc):
        raise ValueError(f"不在平衡資料集或為空：{set(scs) - set(allsc)}")
    for sc in scs:
        t0 = time.perf_counter(); r = run_scene(sc, allsc[sc]); gc.collect()
        print(f"{sc}: nodes={len(r['nodes'])} on={sum(map(sum, r['on']))} fb={sum(v == 1 for row in r['front_back'] for v in row)} "
              f"lr={sum(v == 1 for row in r['left_right'] for v in row)} t={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
