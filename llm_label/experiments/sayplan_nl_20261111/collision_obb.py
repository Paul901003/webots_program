#!/usr/bin/env python3
"""collision_obb.py — 物理夾取測試用的「貼合旋轉 Box」碰撞體（2026-11-12 使用者「好」）。
原因：_make_vrml 用網格軸對齊外框當 Box/Cylinder 碰撞體，網格在原始座標斜放時碰撞框遠大於實物
  （grasp_contact_diag.json：pudding_box 合爪時手指壓在碰撞框頂面 z≈3.4 cm，接觸點在實物外）。
做法（每物體）：YCB google_16k/textured.obj 頂點投影 xy → trimesh.bounds.oriented_bounds_2D 最小面積外接矩形
  （角 θ、中心、長 L、寬 W）；高 H＝網格 z 範圍，z 中心＝網格 z 範圍中點（與 _make_vrml 的半高/生成高度一致）。
  translation 以 Solid 原點（＝ycb_geometries.json center＝網格外框中心，已核對）為基準：矩形中心 − center。
換哪些（使用者確認的規則）：SHAPE_TABLE 為 Box 的全部；Cylinder 且底面長寬比 ≥ 1.1（1.1 為我們訂的門檻）；Sphere 與圓 Cylinder 不換。
  只處理 grasp_phys_ros2.json 有測的 48 物體。
輸出：同資料夾 collision_obb.json {name: {size:[L,W,H], translation:[x,y,z], theta, shape_orig, aspect}}。
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "controllers" / "ycb_supervisor_four_view_multi"))
import config as C  # noqa: E402  SHAPE_TABLE（該資料夾自己的 config）

ASPECT_THR = 1.1


def main():
    G = json.loads((REPO / "controllers" / "ycb_supervisor" / "ycb_geometries.json").read_text())
    names = sorted({r["name"] for r in json.loads((HERE / "grasp_phys_ros2.json").read_text())})
    out = {}
    for n in names:
        m = trimesh.load(REPO / "urdfs" / "ycb_assets" / n / "google_16k" / "textured.obj", force="mesh")
        T, ext = trimesh.bounds.oriented_bounds_2D(m.vertices[:, :2])
        Ti = np.linalg.inv(T); ctr = Ti @ [0.0, 0.0, 1.0]; theta = float(np.arctan2(Ti[1, 0], Ti[0, 0]))
        shp = C.SHAPE_TABLE[n]; aspect = float(max(ext) / min(ext))
        if shp == "Sphere" or (shp == "Cylinder" and aspect < ASPECT_THR):
            continue
        c = G[n]["center"]; zlo, zhi = m.bounds[0][2], m.bounds[1][2]
        out[n] = dict(size=[float(ext[0]), float(ext[1]), float(zhi - zlo)],
                      translation=[float(ctr[0] - c["x"]), float(ctr[1] - c["y"]), float((zlo + zhi) / 2 - c["z"])],
                      theta=theta, shape_orig=shp, aspect=round(aspect, 3))
    (HERE / "collision_obb.json").write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, aspect_thr=ASPECT_THR,
                                                                              mesh="google_16k/textured.obj"), obb=out), indent=1))
    print(len(out), "物體換碰撞體：", sorted(out))


if __name__ == "__main__":
    main()
