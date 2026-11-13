#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_sg_stkb_world.py — T2（g17）用 GT 場景圖：一場一張；on、前後左右（世界座標）全局一份；只有 blocks_access 每視角（使用者 2026-11-10）。
前後左右定義同 g17 定案第 13 點（plan_llava_g17.dir_states）：前方＝世界 +x、右邊＝世界 −y；d＝centroid_m[A] − centroid_m[B]（取本檔
四捨五入到 0.1 mm 後存的 centroid_m，與 dir_states 讀的值相同）；dx > 0.03 → A 在 B 前、< −0.03 → 後；dy > 0.03 → A 在 B 左、< −0.03 → 右；死區不產生。build_perview_sg.py（2026-10-11 舊設計）另算「每視角前後左右」寫進檔案，g17 不讀（grep T2 全鏈路 0 處），
且相機在兩物體中點正上方時 raise（stkb3_scene0071 等）→ 本檔不算該欄位。build_perview_sg.py 不改。
計算與 build_perview_sg.run_scene 相同（逐行沿用）：節點＝gt.json objects_full；質心＝eval_mesh.solid_mesh_occ(use_cache=False)
實心體素中心平均（網格 srp_hull_mv2_v12_am1 hull.npz；>50 voxel，斷言＝objects_full）；on、blocks_access 取 relations.json 原樣；
視角＝A-3 selected_n12（斷言＝annotations 視角）。
注意：solid_mesh_occ 每次重算體素數差 1–2 個（實測 stkb3_scene0001 三次），質心差 ≤0.1 mm → 建一次即凍結，下游只讀本輸出。
輸出：data/eval/llm_label_sg_stkb_world/<scene>/scene_graph.json（已存在則 raise）。
用法：llm_label/build_sg_stkb_world.py <scene ...>
"""
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "srp" / "io"))
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import eval_mesh as EM                        # noqa: E402
from labels import label_dir                  # noqa: E402
from viewpoints import selected_view_names    # noqa: E402

OUT_ROOT = "llm_label_sg_stkb_world"
GRID_HULL = "srp_hull_mv2_v12_am1"
MIN_VOX = 50
DIR_THR = 0.03                                # 同 plan_llava_g17.DIR_THR


def run_scene(sc):
    out = REPO / "data" / "eval" / OUT_ROOT / sc
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")
    ld = label_dir(sc)
    objs = list(json.loads((ld / "scene_graph_gt" / "gt.json").read_text())["objects_full"])
    idx = {n: i for i, n in enumerate(objs)}
    N = len(objs)
    z = np.load(REPO / "data" / "eval" / GRID_HULL / sc / "hull.npz")
    gm, vs, shape = z["grid_min"], float(z["voxel_size"]), z["occupancy"].shape
    occ = EM.solid_mesh_occ(sc, gm, vs, shape, use_cache=False)
    kept = [n for n, o in occ.items() if int(o.sum()) > MIN_VOX]
    if set(kept) != set(objs):
        raise ValueError(f"{sc}: 實心佔據 >{MIN_VOX} 的物體 {sorted(kept)} != objects_full {sorted(objs)}")
    cen = {n: (gm + (np.array(np.nonzero(occ[n])).T + 0.5) * vs).mean(0) for n in objs}
    ann = json.loads((ld / "actual" / "annotations.json").read_text())
    cams = {Path(i["file_name"]).stem for i in ann["images"]}
    views = sorted(selected_view_names(12))
    if cams != set(views):
        raise ValueError(f"{sc}: annotations 視角 != A-3 selected_n12")
    rel = json.loads((ld / "relations.json").read_text())["relations"]
    on = np.zeros((N, N), int)
    blk = {v: np.zeros((N, N), int) for v in views}
    for r in rel:
        if r["type"] == "on":
            on[idx[r["x"]], idx[r["y"]]] = 1
        elif r["type"] == "blocks_access":
            if r["view"] not in blk:
                raise ValueError(f"{sc}: blocks_access 視角 {r['view']} 不在 A-3 12 視角")
            blk[r["view"]][idx[r["x"]], idx[r["y"]]] = 1
    nodes = [dict(id=i, name=n, centroid_m=[round(float(x), 4) for x in cen[n]]) for i, n in enumerate(objs)]
    fb = np.zeros((N, N), int); lr = np.zeros((N, N), int)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            dx = nodes[i]["centroid_m"][0] - nodes[j]["centroid_m"][0]; dy = nodes[i]["centroid_m"][1] - nodes[j]["centroid_m"][1]
            fb[i, j] = 1 if dx > DIR_THR else 2 if dx < -DIR_THR else 0
            lr[i, j] = 1 if dy > DIR_THR else 2 if dy < -DIR_THR else 0
    out.mkdir(parents=True)
    res = dict(scene=sc, nodes=nodes, views=views, on=on.tolist(), front_back=fb.tolist(), left_right=lr.tolist(),
               blocks_access={v: blk[v].tolist() for v in views},
               legend=dict(on="on[A][B]=1: A 在 B 上", blocks_access="[V][A][B]=1: 視角 V 下 A 擋 B",
                           front_back="[A][B]: 0 無/1 A在B前/2 A在B後（世界座標，前＝+x，死區 0.03 m；全局一份）",
                           left_right="[A][B]: 0 無/1 A在B左/2 A在B右（世界座標，右＝−y，死區 0.03 m；全局一份）"),
               build_meta=dict(script="llm_label/build_sg_stkb_world.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                               labels_dir=str(ld.relative_to(REPO)), grid_hull=GRID_HULL, min_vox=MIN_VOX, dir_thr_m=DIR_THR, direction="world: front=+x, right=-y (同 plan_llava_g17.dir_states)",
                               centroid="solid_mesh_occ(use_cache=False) voxel-center mean（每次重算差 ≤0.1 mm，本檔為凍結版）"))
    (out / "scene_graph.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    for sc in sys.argv[1:]:
        t0 = time.perf_counter()
        r = run_scene(sc)
        print(f"{sc}: nodes={len(r['nodes'])} on={sum(map(sum, r['on']))} t={time.perf_counter() - t0:.1f}s", flush=True)
