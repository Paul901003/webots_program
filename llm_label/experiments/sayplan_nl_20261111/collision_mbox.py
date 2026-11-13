#!/usr/bin/env python3
"""collision_mbox.py — 多 Box 組合碰撞體（2026-11-12 使用者「b」「好」：V-HACD 凸分解 K=8，每塊套 3D 旋轉 Box）。
原因：單一貼合旋轉 Box（collision_obb.json）對彎曲/細長物體仍胖，grasp_phys_ros2_obb.json 合爪接觸點離實物表面中位 9–31 mm
  （spatula、banana、scissors、spoon、螺絲起子、pear、clamp、bleach…），夾到的是碰撞框多出的空間。
做法（每物體，同 collision_obb.json 的 24 物體）：
  1. YCB google_16k/textured.obj → trimesh convex_decomposition（vhacdx＝V-HACD），maxConvexHulls=K（8，我們的選擇，無文獻依據）。
  2. 每塊凸形 → bounding_box_oriented（3D 任意方向最小外接 Box）。
  3. 轉成 Solid 座標（原點＝ycb_geometries center）：translation、rotation（軸角）、size。
幾何檢查（不開 Webots）：
  excess_mm：Box 組合「外表面」取樣點（落在其他 Box 內的內部面點剔除）到實物網格表面距離（中位/最大）＝碰撞體多出來的厚度。
  cover：網格頂點落在任一 Box 內（容差 0.1 mm）的比例；<1 表示有實物部分沒有碰撞體。
  同樣指標也算單一旋轉 Box（collision_obb.json）供對照。
輸出：同資料夾 collision_mbox.json {name: {boxes:[{size,translation,axis_angle}], n, excess/cover…}}；stdout 表。
"""
import json
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
K, N_SAMPLE, TOL, SEED = 8, 20000, 1e-4, 0


def axis_angle(R):
    ang = float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if ang < 1e-9:
        return [0.0, 0.0, 1.0, 0.0]
    if abs(ang - np.pi) < 1e-6:
        w, v = np.linalg.eigh((R + np.eye(3)) / 2); ax = v[:, np.argmax(w)]
    else:
        ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
    return [float(ax[0]), float(ax[1]), float(ax[2]), ang]


def boxes_metrics(mesh, boxes):
    """boxes：[(T 4×4 網格座標, extents)]。回傳 excess 中位/最大 (m)、cover。"""
    rng = np.random.default_rng(SEED)
    bm = [trimesh.creation.box(extents=e, transform=T) for T, e in boxes]
    areas = np.array([b.area for b in bm]); cnt = np.maximum(1, (N_SAMPLE * areas / areas.sum()).astype(int))
    pts = []
    for i, (b, c) in enumerate(zip(bm, cnt)):
        p, _ = trimesh.sample.sample_surface(b, c, seed=int(rng.integers(1 << 30)))
        inside_other = np.zeros(len(p), bool)
        for j, (T, e) in enumerate(boxes):
            if j == i:
                continue
            q = (p - T[:3, 3]) @ T[:3, :3]
            inside_other |= np.all(np.abs(q) < e / 2 - TOL, axis=1)
        pts.append(p[~inside_other])
    pts = np.vstack(pts)
    _, dist, _ = trimesh.proximity.closest_point(mesh, pts)
    v = mesh.vertices; covered = np.zeros(len(v), bool)
    for T, e in boxes:
        q = (v - T[:3, 3]) @ T[:3, :3]; covered |= np.all(np.abs(q) <= e / 2 + TOL, axis=1)
    return float(np.median(dist)), float(dist.max()), float(covered.mean())


def main():
    G = json.loads((REPO / "controllers" / "ycb_supervisor" / "ycb_geometries.json").read_text())
    OBB = json.loads((HERE / "collision_obb.json").read_text())["obb"]
    out = {}
    print(f"| 物體 | 塊數 | 單Box 多出厚度 中位/最大 mm | 單Box 包住比例 | 多Box 多出厚度 中位/最大 mm | 多Box 包住比例 |")
    for n in sorted(OBB):
        m = trimesh.load(REPO / "urdfs" / "ycb_assets" / n / "google_16k" / "textured.obj", force="mesh")
        c = np.array([G[n]["center"][k] for k in "xyz"])
        parts = m.convex_decomposition(maxConvexHulls=K)
        boxes = []
        for p in parts:
            bb = p.bounding_box_oriented; boxes.append((np.array(bb.primitive.transform), np.array(bb.primitive.extents)))
        o = OBB[n]; th = o["theta"]
        T1 = np.eye(4); T1[:3, :3] = [[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]
        T1[:3, 3] = np.array(o["translation"]) + c
        e1 = mesh_med1, mesh_max1, cov1 = boxes_metrics(m, [(T1, np.array(o["size"]))])
        e2 = med2, max2, cov2 = boxes_metrics(m, boxes)
        out[n] = dict(n=len(boxes), boxes=[dict(size=e.tolist(), translation=(T[:3, 3] - c).tolist(), axis_angle=axis_angle(T[:3, :3]))
                                           for T, e in boxes],
                      excess_med_mm=round(med2 * 1000, 1), excess_max_mm=round(max2 * 1000, 1), cover=round(cov2, 4),
                      obb_excess_med_mm=round(mesh_med1 * 1000, 1), obb_excess_max_mm=round(mesh_max1 * 1000, 1), obb_cover=round(cov1, 4))
        print(f"| {n} | {len(boxes)} | {e1[0]*1000:.1f} / {e1[1]*1000:.1f} | {cov1*100:.1f}% | {e2[0]*1000:.1f} / {e2[1]*1000:.1f} | {cov2*100:.1f}% |", flush=True)
    (HERE / "collision_mbox.json").write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, K=K, decomposition="trimesh.convex_decomposition (vhacdx)",
                                                                               box="bounding_box_oriented", n_sample=N_SAMPLE, tol=TOL, seed=SEED,
                                                                               mesh="google_16k/textured.obj"), mbox=out), indent=1))


if __name__ == "__main__":
    main()
