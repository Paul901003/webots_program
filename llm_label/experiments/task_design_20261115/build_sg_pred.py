#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_sg_pred.py — §16.2：GNL390 預測實例 → 預測場景圖（TASK_SPEC.md §16.2，使用者 2026-11-17 確認，含 on 算法）。
節點＝instances.npz labels 中有體素的每個實例（含過切碎片），依 label 編號排序給 O 編號；不帶名稱（name=None，規劃時依題目命名）。
質心＝實例全部佔據體素中心平均（同 rel_recall.centroid），四捨五入 0.1 mm（同 build_sg_stkb_world 存法）。
on＝srp/stage4_probe/a1_rule.entity_geom＋rule_on（PEN 0.015、GAP 0.03、ON_XY 0.30；與 gt_relations.compute_on 條件參數相同，點集換實例體素中心）。
前後左右＝build_sg_stkb_world 同算法（前＝+x、右＝−y、死區 0.03 m，用四捨五入後的質心）。blocks_access 不算（§12 #1）。
斷言：labels 形狀、grid_min、voxel_size 與 srp_hull_mv2_v12_am1/<scene>/hull.npz 相同；instances.json meta＝merge_gbm_guard.py、prob_thr 0.9、theta 1.01、oof。
輸出：data/eval/llm_label_sg_pred_gnl390/<scene>/scene_graph.json（已存在 raise）。
用法：build_sg_pred.py <scene ...> | --all
"""
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "srp" / "stage4_probe")); sys.path.insert(0, str(HERE))
import a1_rule as A1              # noqa: E402
import sg_pred_common as C        # noqa: E402

OUT_ROOT = "llm_label_sg_pred_gnl390"
DIR_THR = 0.03


def run_scene(sc, sub):
    out = C.EVAL / OUT_ROOT / sc
    if out.exists():
        raise FileExistsError(out)
    ir = C.INST_ROOTS[sub]
    z = np.load(C.EVAL / ir / sc / "instances.npz")
    h = np.load(C.EVAL / C.HULL_ROOT / sc / "hull.npz")
    labels, gm, vs = z["labels"], z["grid_min"], float(z["voxel_size"])
    if labels.shape != h["occupancy"].shape or not np.array_equal(gm, h["grid_min"]) or vs != float(h["voxel_size"]):
        raise RuntimeError(f"{sc}: 實例網格與 hull 不符")
    im = json.loads((C.EVAL / ir / sc / "instances.json").read_text())["meta"]
    if (im["script"], im["prob_thr"], im["theta"], im["oof"]) != ("merge_gbm_guard.py", 0.9, 1.01, True):
        raise RuntimeError(f"{sc}: instances meta 不符 {im}")
    ks = [int(k) for k in np.unique(labels) if k > 0]
    G, nodes = {}, []
    for i, k in enumerate(ks):
        occ = labels == k
        G[i] = A1.entity_geom(occ, gm, vs)
        c = (gm + (np.array(np.nonzero(occ)).T + 0.5) * vs).mean(0)
        nodes.append(dict(id=i, name=None, label=k, n_vox=int(occ.sum()), centroid_m=[round(float(x), 4) for x in c]))
    N = len(ks)
    on = np.zeros((N, N), int)
    for _, x, y in A1.rule_on(G):
        on[x, y] = 1
    fb = np.zeros((N, N), int); lr = np.zeros((N, N), int)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            dx = nodes[i]["centroid_m"][0] - nodes[j]["centroid_m"][0]; dy = nodes[i]["centroid_m"][1] - nodes[j]["centroid_m"][1]
            fb[i, j] = 1 if dx > DIR_THR else 2 if dx < -DIR_THR else 0
            lr[i, j] = 1 if dy > DIR_THR else 2 if dy < -DIR_THR else 0
    out.mkdir(parents=True)
    res = dict(scene=sc, nodes=nodes, on=on.tolist(), front_back=fb.tolist(), left_right=lr.tolist(), blocks_access=None,
               legend=dict(on="on[A][B]=1: A 在 B 上", front_back="[A][B]: 0 無/1 A在B前/2 A在B後（前＝+x，死區 0.03 m）",
                           left_right="[A][B]: 0 無/1 A在B左/2 A在B右（右＝−y，死區 0.03 m）", name="None：預測節點無名稱，規劃時依題目命名"),
               build_meta=dict(script="llm_label/experiments/task_design_20261115/build_sg_pred.py",
                               built=datetime.datetime.now().isoformat(timespec="seconds"), instances=f"data/eval/{ir}/{sc}/instances.npz",
                               instances_meta=im, subset=sub, grid_hull=C.HULL_ROOT, on_rule="srp/stage4_probe/a1_rule.rule_on",
                               on_params=dict(PEN=A1.PEN, GAP=A1.GAP, ON_XY=A1.ON_XY), dir_thr_m=DIR_THR,
                               direction="world: front=+x, right=-y (同 build_sg_stkb_world / plan_llava_g17.dir_states)",
                               centroid="實例全部佔據體素中心平均", blocks_access="不算（TASK_SPEC §12 #1）"))
    (out / "scene_graph.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def main(argv):
    allsc = C.scenes()
    scs = sorted(allsc) if argv == ["--all"] else argv
    bad = [s for s in scs if s not in allsc]
    if bad:
        raise ValueError(f"不在平衡資料集：{bad}")
    for sc in scs:
        t0 = time.perf_counter(); r = run_scene(sc, allsc[sc])
        print(f"{sc}: nodes={len(r['nodes'])} on={sum(map(sum, r['on']))} t={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
