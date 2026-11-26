#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gt_bbox_labels.py — 用 GT 網格的 bbox 給 hull voxel 真實物體標籤(不經遮罩、不經預測)。

★ 新檔(2026-11-24,使用者指定做法)。唯讀上游,只寫新 root data/eval/srp_hull_gtbbox_am1/。

為什麼:
  2D 遮罩版純度與分群投票同機制(看不到分群自己的錯);「離哪個網格最近」會把幻影 voxel
  硬塞給某物體。使用者指定:用 bbox 框住每個 GT 網格,bbox 內的 voxel 給該網格的真實標籤,
  不在任何 bbox 內的 = 幻影(label 0)。

拿什麼:
  data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz            occupancy / surface / grid_min / voxel_size
  labels/<場>/actual/annotations.json                     各物體 position_m / rotation_axis_angle(GT 位姿)
  urdfs/ycb_assets/<name>/google_16k/*                    CAD 網格(eval_mesh.load_mesh)
做什麼:
  bbox = 物體【自身座標系】的軸對齊框(網格頂點 - ycb_center 的 min/max),隨 GT 位姿旋轉平移
         → 世界座標下是有方向的框(OBB)。擺放變換與 eval_mesh / eval_geom3d.mesh_world 同一套:
         world = (v - ycb_center) @ R.T + position_m。
  voxel 中心 = grid_min + (idx + 0.5) * voxel_size(同 eval_geom3d:233)。
  對每個 occupancy voxel:轉到各物體自身座標系,落在該框內 → 屬於該物體。
    恰在 1 個框內  → label = 該物體索引(1..N,依 annotations 物體順序)
    不在任何框內  → 0(幻影:hull 雕過頭,不屬於任何物體)
    同時在 ≥2 個框內 → N+1(重疊:bbox 無法判定,另外標,不硬給)
輸出:data/eval/srp_hull_gtbbox_am1/<場>/instances.npz
  labels(全 occupancy,含內部)、grid_min、voxel_size、occupancy、
  build_meta(hull_root、labelmap{索引:物體名}、overlap_label、各類 voxel 數)
一致性檢查(raise):
  - 每個 GT 物體都要找得到網格(找不到不跳過)
  - 物體名稱每場唯一
  - 0 + 單一物體 + 重疊 的 voxel 數加總 == occupancy voxel 數
用法:./gt_bbox_labels.py <scene> [<scene> ...]
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
sys.path.insert(0, str(REPO / "srp" / "io"))
import eval_mesh as EM                       # noqa: E402

EVAL = REPO / "data" / "eval"
HULL_ROOT = "srp_hull_mv2_v12_am1"
OUT_ROOT = "srp_hull_gtbbox_am1"


def run(sc):
    hz = np.load(EVAL / HULL_ROOT / sc / "hull.npz")
    occ = hz["occupancy"].astype(bool)
    gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"])
    objs = EM.gt_objects(sc)
    if not objs:
        raise ValueError(f"{sc}: annotations 無物體")
    names = [o["name"] for o in objs]
    if len(set(names)) != len(names):
        raise ValueError(f"{sc}: 物體名稱重複 {names}")
    idx = np.array(np.nonzero(occ)).T
    C = gm + (idx + 0.5) * vs
    inside = np.zeros((len(objs), len(C)), bool)
    for i, o in enumerate(objs):
        m = EM.load_mesh(o["name"])
        if m is None:
            raise FileNotFoundError(f"{sc}: 找不到網格 {o['name']}")
        V = np.asarray(m.vertices) - EM.ycb_center(o["name"])
        lo, hi = V.min(0), V.max(0)
        aa = o.get("rotation_axis_angle", [0, 1, 0, 0])
        R = EM.aa_to_mat(aa[:3], aa[3])
        P = (C - np.asarray(o["position_m"], float)) @ R      # world → 物體自身座標(R^T 作用於列向量)
        inside[i] = np.all((P >= lo) & (P <= hi), axis=1)
    cnt = inside.sum(0)
    lab = np.zeros(len(C), np.int32)
    one = cnt == 1
    lab[one] = inside[:, one].argmax(0) + 1
    ov = len(objs) + 1
    lab[cnt >= 2] = ov
    n0, n1, n2 = int((cnt == 0).sum()), int(one.sum()), int((cnt >= 2).sum())
    if n0 + n1 + n2 != len(C):
        raise AssertionError(f"{sc}: voxel 分類加總不符")
    labels = np.zeros(occ.shape, np.int32)
    labels[tuple(idx.T)] = lab
    per_obj = {names[i]: int((lab == i + 1).sum()) for i in range(len(objs))}
    meta = dict(script="gt_bbox_labels.py", when=datetime.now().isoformat(timespec="seconds"),
                hull_root=HULL_ROOT, bbox="object-frame AABB (OBB in world), from CAD vertices",
                labelmap={str(i + 1): n for i, n in enumerate(names)}, overlap_label=ov,
                n_occ=len(C), n_phantom=n0, n_single=n1, n_overlap=n2, per_obj=per_obj)
    out = EVAL / OUT_ROOT / sc; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "instances.npz", labels=labels, grid_min=hz["grid_min"],
                        voxel_size=hz["voxel_size"], occupancy=hz["occupancy"],
                        build_meta=json.dumps(meta, ensure_ascii=False))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    for sc in a.scenes:
        m = run(sc)
        print(f"{sc}: occupancy {m['n_occ']}  幻影(0) {m['n_phantom']}  單一物體 {m['n_single']}  "
              f"重疊(label {m['overlap_label']}) {m['n_overlap']}")
        for k, n in m["labelmap"].items():
            print(f"    label {k} = {n}  voxel {m['per_obj'][n]}")


if __name__ == "__main__":
    main()
