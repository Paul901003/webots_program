#!/usr/bin/env python3
"""grasp_obb_report.py — 合併物理夾取結果並算「合爪後接觸點到實物網格表面距離」（2026-11-12 使用者「先用a」）。
輸入：grasp_phys_ros2.json（原碰撞體，48 物體 × 4 yaw＝192 筆）、grasp_phys_ros2_obb.json（collision_obb.json 的 24 物體換貼合旋轉 Box 後重跑 96 筆）。
合併：obb 檔有的 (物體, yaw) 用 obb 結果，其餘用原結果；每筆標 collision（orig／obb）。
距離：contacts_closed.robot 的每個接觸點（世界座標）→ 以物體位姿（pos、rot 3×3，Solid 原點＝ycb_geometries center）轉到網格座標
  → |trimesh signed_distance| 到 google_16k/textured.obj（網格非封閉，故取絕對值＝到表面距離）。只有 obb 檔有 contacts_closed（原 192 筆沒記）。
輸出：stdout 表（每物體 × yaw）；grasp_phys_merged.json。
"""
import json
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def main():
    G = json.loads((REPO / "controllers" / "ycb_supervisor" / "ycb_geometries.json").read_text())
    orig = json.loads((HERE / "grasp_phys_ros2.json").read_text())
    obb = json.loads((HERE / "grasp_phys_ros2_obb.json").read_text())
    ob = {(r["name"], r["yaw"]): r for r in obb}
    meshes = {}
    rows = []
    for r in orig:
        k = (r["name"], r["yaw"]); x = ob.get(k, r)
        d_med = d_max = None; nct = None
        cc = x.get("contacts_closed")
        if cc is not None:
            P = np.array([p[:3] for p in cc["robot"]]); nct = len(P)
            if nct:
                if k[0] not in meshes:
                    meshes[k[0]] = trimesh.load(REPO / "urdfs" / "ycb_assets" / k[0] / "google_16k" / "textured.obj", force="mesh")
                c = G[k[0]]["center"]; R = np.array(cc["rot"]).reshape(3, 3)
                q = (P - np.array(cc["pos"])) @ R + [c["x"], c["y"], c["z"]]
                dist = np.abs(trimesh.proximity.signed_distance(meshes[k[0]], q))
                d_med, d_max = float(np.median(dist)), float(dist.max())
        rows.append(dict(name=k[0], yaw=k[1], collision=x.get("collision", "orig"), success=x["success"], grip_detect=x["grip_detect"],
                         dz=x["dz"], fingers_closed=x["fingers_closed"], close_finger_planned=x["close_finger_planned"],
                         n_contacts=nct, contact_dist_med_mm=None if d_med is None else round(d_med * 1000, 1),
                         contact_dist_max_mm=None if d_max is None else round(d_max * 1000, 1),
                         orig_success=r["success"]))
    if len(rows) != 192 or len(ob) != 96 or any(k not in {(r["name"], r["yaw"]) for r in orig} for k in ob):
        raise RuntimeError(f"筆數不符：合併 {len(rows)}、obb {len(ob)}")
    (HERE / "grasp_phys_merged.json").write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name,
                                                                                  inputs=["grasp_phys_ros2.json", "grasp_phys_ros2_obb.json"]),
                                                                  rows=rows), indent=1, ensure_ascii=False))
    for x in rows:
        print(json.dumps(x, ensure_ascii=False))


if __name__ == "__main__":
    main()
