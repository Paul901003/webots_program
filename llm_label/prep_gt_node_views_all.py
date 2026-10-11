#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""prep_gt_node_views_all.py — GT 場景圖節點 → 全部有遮罩視角的 GT 遮罩裁切（給 LLaVA 逐張辨識用）

與 prep_gt_node_views.py 唯一差別：取「面積 > 0 的全部視角」（K=12，不再只取前 5），輸出到新 root。

用途（2026-10-11，arm-ros2-capture 題目 Phase 2 第一步：節點語意標籤；任務規劃另檔）：
  節點 = GT 場景圖（srp/stage3_graph/scene_graph_gt.py 產的 gt.json）的物體；
  節點 ID = gt.json `objects_full` 的索引 0..N-1。
  ⚠ 不用 gt.json 的 `objects`/`centroids`：簡稱當 key，同名物（例 stkb3_scene0001 兩個 *_box）
    質心互蓋（3 物只存 2 個質心，已驗證）。
  節點影像 = 該物體在 12 個 A-3 視角的 GT modal 遮罩，面積 > 0 的全部視角（依面積降冪排序記 rank）。

輸入（全部唯讀）：
  data/labels/<類>/<數>/<scene>/scene_graph_gt/gt.json        objects_full
  data/labels/<類>/<數>/<scene>/actual/annotations.json       COCO：images(file_name)、categories、
                                                               annotations.segmentation(RLE)
  data/labels/<類>/<數>/<scene>/actual/images/<view>.png      原圖（GT 遮罩產生時的同一組影像；
                                                               與 captures_fast 是不同拍攝，使用者定案用這組）
  斷言：objects_full 集合 == annotations 物體類別（排除 ur5e）；視角集合 == selected_view_names(12)。

每節點演算法：
  (a) 12 視角各解 RLE → M_v；area_v = |M_v|
  (b) area_v > 0 的視角全取（K=12 = 視角總數），依 area 降冪記 rank
  (c) 裁切：bbox 各邊外擴 10%（裁到畫面內）→ 遮罩外塗灰 128 → 補正方形（灰）→ 縮 336×336
      （逐張推論，每張 1 圖）

輸出（新 root；<scene> 已存在則 raise，不覆蓋）：
  data/eval/llm_label_gtsg_llava_next8b_perview/<scene>/crops/node{i}_{view}.png
  data/eval/llm_label_gtsg_llava_next8b_perview/<scene>/node_views.json（含 build_meta）

用法：
  llm_label/prep_gt_node_views_all.py nb3_scene0001 occb3_scene0001 stkb3_scene0001
"""
import argparse
import ast
import datetime
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pycocotools.mask as mu

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "srp" / "io"))
from labels import label_dir                 # noqa: E402
from viewpoints import selected_view_names   # noqa: E402

OUT_ROOT = "llm_label_gtsg_llava_next8b_perview"
EXCLUDE_CATS = {"ur5e"}                      # 手臂不是場景圖節點
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}  # = match_eval_v2.GEX，僅標註
K = 12                                       # = 視角總數 → 全取
MARGIN = 0.10
SIZE = 336
GRAY = 128


def masked_crop(rgb, m):
    H, W = m.shape
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    mx, my = int(round((x1 - x0) * MARGIN)), int(round((y1 - y0) * MARGIN))
    x0, x1 = max(0, x0 - mx), min(W, x1 + mx)
    y0, y1 = max(0, y0 - my), min(H, y1 + my)
    c = rgb[y0:y1, x0:x1].copy()
    c[~m[y0:y1, x0:x1]] = GRAY
    h, w = c.shape[:2]
    s = max(h, w)
    sq = np.full((s, s, 3), GRAY, np.uint8)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = c
    return cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA), [int(x0), int(y0), int(x1), int(y1)]


def run_scene(sc):
    ld = label_dir(sc)
    out = REPO / "data" / "eval" / OUT_ROOT / sc
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")
    sg = json.loads((ld / "scene_graph_gt" / "gt.json").read_text())
    objs = list(sg["objects_full"])
    if len(set(objs)) != len(objs):
        raise ValueError(f"{sc}: objects_full 有重複完整名 {objs}")
    ann = json.loads((ld / "actual" / "annotations.json").read_text())
    cats = {str(c["id"]): c["name"] for c in ann["categories"]}
    ann_objs = {n for n in cats.values() if n not in EXCLUDE_CATS}
    if ann_objs != set(objs):
        raise ValueError(f"{sc}: 場景圖物體 {sorted(objs)} != annotations 物體 {sorted(ann_objs)}")
    views = {str(i["id"]): Path(i["file_name"]).stem for i in ann["images"]}
    if set(views.values()) != set(selected_view_names(12)):
        raise ValueError(f"{sc}: annotations 視角 {sorted(views.values())} != A-3 selected_n12")

    seg = {}                                          # (物體完整名, view) -> RLE
    for a in ann["annotations"]:
        name = cats[str(a["category_id"])]
        if name in EXCLUDE_CATS:
            continue
        key = (name, views[str(a["image_id"])])
        if key in seg:
            raise ValueError(f"{sc}: {key} 有多筆 annotation")
        s = a["segmentation"]
        seg[key] = ast.literal_eval(s) if isinstance(s, str) else s

    (out / "crops").mkdir(parents=True)
    rgb_cache = {}
    nodes = []
    for nid, name in enumerate(objs):
        vs = []
        for v in sorted(set(views.values())):
            rle = seg.get((name, v))
            if rle is None:
                vs.append(dict(view=v, area=0, has_annotation=False, _m=None))
                continue
            m = mu.decode(rle).astype(bool)
            vs.append(dict(view=v, area=int(m.sum()), has_annotation=True, _m=m))
        vs.sort(key=lambda r: -r["area"])
        for rank, r in enumerate(vs):
            r["rank"] = rank + 1
            r["selected"] = rank < K and r["area"] > 0
            m = r.pop("_m")
            if r["selected"]:
                v = r["view"]
                if v not in rgb_cache:
                    ip = ld / "actual" / "images" / f"{v}.png"
                    im = cv2.imread(str(ip))
                    if im is None:
                        raise FileNotFoundError(ip)
                    if im.shape[:2] != m.shape:
                        raise ValueError(f"{sc} {v}: 影像 {im.shape[:2]} != 遮罩 {m.shape}")
                    rgb_cache[v] = im
                crop, box = masked_crop(rgb_cache[v], m)
                r["crop"] = f"crops/node{nid}_{v}.png"
                r["crop_box_xyxy"] = box
                cv2.imwrite(str(out / r["crop"]), crop)
        nodes.append(dict(node=nid, gt_name=name, gt_is_gex=name.split("_", 1)[-1] in GEX,
                          n_views_nonzero=sum(r["area"] > 0 for r in vs),
                          n_selected=sum(r["selected"] for r in vs), views=vs))
    res = dict(scene=sc, nodes=nodes, build_meta=dict(
        script="llm_label/prep_gt_node_views_all.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        scene_graph=str((ld / "scene_graph_gt" / "gt.json").relative_to(REPO)),
        annotations=str((ld / "actual" / "annotations.json").relative_to(REPO)),
        images=str((ld / "actual" / "images").relative_to(REPO)),
        node_id="index in gt.json objects_full", exclude_cats=sorted(EXCLUDE_CATS),
        select="all_nonzero (area_desc rank)", K=K, margin=MARGIN, size=SIZE, gray=GRAY))
    (out / "node_views.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    for sc in a.scenes:
        r = run_scene(sc)
        print(f"== {sc}  nodes={len(r['nodes'])}")
        for n in r["nodes"]:
            sel = [v for v in n["views"] if v["selected"]]
            print(f"  node{n['node']}  {n['gt_name']}{' [GEX]' if n['gt_is_gex'] else ''}  "
                  f"views_nonzero={n['n_views_nonzero']}  sel={n['n_selected']}  "
                  f"sel_views={[v['view'] for v in sel]}  areas={[v['area'] for v in sel]}")


if __name__ == "__main__":
    main()
