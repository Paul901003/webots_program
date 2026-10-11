#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_perview_sg.py — 每視角場景圖：on 全局；blocks_access、左右、前後 每視角一份（不做上下）

用途（2026-10-11，arm-ros2-capture 題目：任務規劃的輸入場景圖）。使用者定案：
  堆疊 on 為全局；blocks_access、左右、前後 皆為「每視角一份」。
  （現有 gt.json 的 front_back/left_right 是世界 x/y 全局關係，GT_RELATIONS_SPEC §3 亦註明未錨定視角 → 本檔新算。）

輸入（唯讀）：
  data/labels/<類>/<數>/<scene>/scene_graph_gt/gt.json   objects_full（節點，ID=索引）
  data/labels/<類>/<數>/<scene>/relations.json            on（全局）、blocks_access（帶 view）原樣沿用
  data/labels/<類>/<數>/<scene>/actual/annotations.json   images[].camera_pos_m（相機位置；只用 xy）
  GT 質心：eval_mesh.solid_mesh_occ(use_cache=False) 實心佔據體素中心平均（同 scene_graph_gt.py；
           網格取 data/eval/srp_hull_mv2_v12_am1/<scene>/hull.npz 的 grid_min/voxel_size/shape；
           只留 >50 voxel 的物體，斷言 == objects_full）。以完整名為 key（避開 gt.json centroids 簡稱撞名）。

方向（每視角 V、有序對 A,B；使用者定案 2026-10-11：只看相機→物體的世界 xy 方向，不轉相機座標軸，z 不參與）：
  u = normalize(mid_xy − cam_xy)，mid_xy = (cen_A.xy + cen_B.xy)/2（用中點 → A,B 與 B,A 結果恰相反）
  r = (u_y, −u_x)（俯視、面向 u 的右手邊）；d = cen_A.xy − cen_B.xy
  d·u >  DIR_THR → A 在 B 後；d·u < −DIR_THR → A 在 B 前
  d·r >  DIR_THR → A 在 B 右；d·r < −DIR_THR → A 在 B 左
  落在死區的軸不產生關係。DIR_THR = 0.03 m（沿用 GT_RELATIONS_SPEC 的死區）。
  |mid_xy − cam_xy| < MIN_HDIST(1 cm) → 方向無定義 → raise。
  （舊版用相機座標 x/z：相機俯視使深度軸含高度，堆疊上層物 12 視角全判「前」→ 已棄用，舊輸出已刪。）
矩陣慣例同 gt.json：列 A 為主語，讀「A [關係] B」。
  left_right[V][A][B]：0 無 / 1 左 / 2 右；front_back[V][A][B]：0 無 / 1 前 / 2 後；
  blocks_access[V][A][B]：1 = A 擋 B；on[A][B]：1 = A 在 B 上。

輸出（新 root，<scene> 已存在則 raise）：
  data/eval/llm_label_sg_perview/<scene>/scene_graph.json（含 build_meta）、scene_graph.txt（人讀）
用法：llm_label/build_perview_sg.py nb3_scene0001 occb3_scene0001 stkb3_scene0001
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "srp" / "io"))
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import eval_mesh as EM                        # noqa: E402
from labels import label_dir                  # noqa: E402
from viewpoints import selected_view_names    # noqa: E402

OUT_ROOT = "llm_label_sg_perview"
GRID_HULL = "srp_hull_mv2_v12_am1"
DIR_THR = 0.03
MIN_VOX = 50                                  # 同 scene_graph_gt.py
MIN_HDIST = 0.01
LR = {0: "·", 1: "左", 2: "右"}
FB = {0: "·", 1: "前", 2: "後"}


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
    cam_pos = {Path(i["file_name"]).stem: np.array(i["camera_pos_m"], float) for i in ann["images"]}
    views = sorted(selected_view_names(12))
    if set(cam_pos) != set(views):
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

    lr, fb, min_hd = {}, {}, {}
    for v in views:
        c = cam_pos[v][:2]
        L = np.zeros((N, N), int); F = np.zeros((N, N), int)
        hd = []
        for a in objs:
            for b in objs:
                if a == b:
                    continue
                u = (cen[a][:2] + cen[b][:2]) / 2 - c
                h = float(np.linalg.norm(u))
                if h < MIN_HDIST:
                    raise ValueError(f"{sc} {v} {a},{b}: 相機→中點水平距離 {h:.4f} m < {MIN_HDIST}，方向無定義")
                hd.append(h)
                u = u / h
                r = np.array([u[1], -u[0]])
                d = cen[a][:2] - cen[b][:2]
                i, j = idx[a], idx[b]
                if d @ r > DIR_THR: L[i, j] = 2
                elif d @ r < -DIR_THR: L[i, j] = 1
                if d @ u > DIR_THR: F[i, j] = 2
                elif d @ u < -DIR_THR: F[i, j] = 1
        lr[v], fb[v], min_hd[v] = L, F, round(min(hd), 4)

    out.mkdir(parents=True)
    res = dict(scene=sc, nodes=[dict(id=i, name=n, centroid_m=[round(float(x), 4) for x in cen[n]]) for i, n in enumerate(objs)],
               views=views, on=on.tolist(),
               blocks_access={v: blk[v].tolist() for v in views},
               left_right={v: lr[v].tolist() for v in views}, front_back={v: fb[v].tolist() for v in views},
               legend=dict(on="on[A][B]=1: A 在 B 上", blocks_access="[V][A][B]=1: 視角 V 下 A 擋 B",
                           left_right="[V][A][B]: 0 無/1 A在B左/2 A在B右（世界 xy，相機→中點水平方向的右手軸）",
                           front_back="[V][A][B]: 0 無/1 A在B前/2 A在B後（世界 xy，相機→中點水平方向）"),
               build_meta=dict(script="llm_label/build_perview_sg.py",
                               built=datetime.datetime.now().isoformat(timespec="seconds"),
                               labels_dir=str(ld.relative_to(REPO)), grid_hull=GRID_HULL, dir_thr_m=DIR_THR,
                               min_vox=MIN_VOX, centroid="solid_mesh_occ(use_cache=False) voxel-center mean",
                               direction="world xy only: u=normalize(mid_xy-cam_xy), r=(u_y,-u_x), d=A.xy-B.xy; "
                                         "d·u→前後, d·r→左右; z 不參與",
                               min_hdist_m=MIN_HDIST, camera_pos="actual/annotations.json camera_pos_m (xy)",
                               min_cam_mid_hdist_m=min_hd))
    (out / "scene_graph.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    sh = [f"{i}:{n}" for i, n in enumerate(objs)]
    w = max(len(s) for s in sh)
    lines = [f"場景 {sc}", "節點: " + ", ".join(sh), "", "① on（全局，列A 在 欄B 上）"]
    lines += [f"  {sh[i]} on {sh[j]}" for i in range(N) for j in range(N) if on[i, j]] or ["  （無）"]
    for v in views:
        lines += ["", f"[{v}]  (相機→中點最小水平距離 {min_hd[v]} m)"]
        for name, M, lg in (("左右", lr[v], LR), ("前後", fb[v], FB)):
            lines.append(f"  {name}: 列A→欄B")
            lines.append("    " + " " * w + " " + " ".join(f"{i:>3}" for i in range(N)))
            for i in range(N):
                lines.append("    " + sh[i].ljust(w) + " " + " ".join(f"{lg[M[i, j]] if i != j else '-':>3}" for j in range(N)))
        b = [f"{sh[i]} 擋 {sh[j]}" for i in range(N) for j in range(N) if blk[v][i, j]]
        lines.append("  遮擋: " + ("；".join(b) if b else "（無）"))
    (out / "scene_graph.txt").write_text("\n".join(lines) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    for sc in a.scenes:
        r = run_scene(sc)
        print(f"{sc}: nodes={len(r['nodes'])} on={sum(map(sum, r['on']))} "
              f"cam→mid min hdist={min(r['build_meta']['min_cam_mid_hdist_m'].values()):.4f} m")


if __name__ == "__main__":
    main()
