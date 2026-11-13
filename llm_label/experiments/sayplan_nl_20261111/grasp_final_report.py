#!/usr/bin/env python3
"""grasp_final_report.py — 192 筆最終物理夾取總表（2026-11-13；使用者「1」＝每物體依幾何選碰撞體）。
來源（每 (物體, yaw) 只取一個檔，三檔物體集合互斥且聯集＝48 物體，否則 raise）：
  collision_select.json kind=obb  的 9 物體  → grasp_phys_ros2_obb.json（collision_obb.json 同一組 size/translation/theta）
  collision_select.json kind=mbox 的 15 物體 → grasp_phys_ros2_mbox.json（--collision collision_select.json）
  其餘 24 物體（球、圓柱，原碰撞體）        → grasp_phys_ros2_orig_contacts.json（原碰撞體重跑、補記 contacts_closed）
對照「改前」：grasp_phys_ros2.json（原碰撞體 192 筆，無接觸點）。
接觸點距離：同 grasp_obb_report.py（contacts_closed.robot 世界座標 → 網格座標 → |trimesh signed_distance|，mm）。
輸出：grasp_phys_final.json；stdout 表。
"""
import json
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
YAWS = [0, 45, 90, 135]


def main():
    G = json.loads((REPO / "controllers" / "ycb_supervisor" / "ycb_geometries.json").read_text())
    sel = json.loads((HERE / "collision_select.json").read_text())["collision"]
    before = {(r["name"], r["yaw"]): r for r in json.loads((HERE / "grasp_phys_ros2.json").read_text())}
    names_all = {k[0] for k in before}
    src = {"obb": "grasp_phys_ros2_obb.json", "mbox": "grasp_phys_ros2_mbox.json", "orig": "grasp_phys_ros2_orig_contacts.json"}
    want = {"obb": {n for n, v in sel.items() if v["kind"] == "obb"}, "mbox": {n for n, v in sel.items() if v["kind"] == "mbox"}}
    want["orig"] = names_all - set(sel)
    if len(before) != 192 or len(names_all) != 48 or sum(len(v) for v in want.values()) != 48:
        raise RuntimeError("物體/筆數不符")
    pick = {}
    for kind, f in src.items():
        recs = {(r["name"], r["yaw"]): r for r in json.loads((HERE / f).read_text()) if r["name"] in want[kind]}
        exp = {(n, y) for n in want[kind] for y in YAWS}
        if set(recs) != exp:
            raise RuntimeError(f"{f}: 缺 {sorted(exp - set(recs))[:5]}")
        for k, r in recs.items():
            if r.get("collision", "orig") != kind or "contacts_closed" not in r:
                raise RuntimeError(f"{f} {k}: collision={r.get('collision')} 或無 contacts_closed")
            pick[k] = r
    meshes, rows = {}, []
    for k in sorted(before):
        x = pick[k]; cc = x["contacts_closed"]
        P = np.array([p[:3] for p in cc["robot"]]).reshape(-1, 3); dmed = dmax = None
        if len(P):
            if k[0] not in meshes:
                meshes[k[0]] = trimesh.load(REPO / "urdfs" / "ycb_assets" / k[0] / "google_16k" / "textured.obj", force="mesh")
            c = G[k[0]]["center"]; R = np.array(cc["rot"]).reshape(3, 3)
            q = (P - np.array(cc["pos"])) @ R + [c["x"], c["y"], c["z"]]
            d = np.abs(trimesh.proximity.signed_distance(meshes[k[0]], q)) * 1000
            dmed, dmax = round(float(np.median(d)), 1), round(float(d.max()), 1)
        rows.append(dict(name=k[0], yaw=k[1], collision=x["collision"], success=x["success"], grip_detect=x["grip_detect"],
                         dz=x["dz"], fingers_closed=x["fingers_closed"], close_finger_planned=x["close_finger_planned"],
                         n_contacts=len(P), contact_dist_med_mm=dmed, contact_dist_max_mm=dmax,
                         before_success=before[k]["success"], before_grip_detect=before[k]["grip_detect"], source=src[x["collision"]]))
    (HERE / "grasp_phys_final.json").write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, sources=src,
        before="grasp_phys_ros2.json", select="collision_select.json"), rows=rows), indent=1, ensure_ascii=False))
    print("| 物體 | yaw | 碰撞體 | 改前成功 | 改後成功 | 判定 | 抬升 cm | 接觸點數 | 距離中位 mm | 距離最大 mm |")
    for r in rows:
        print(f"| {r['name']} | {r['yaw']} | {r['collision']} | {'是' if r['before_success'] else '否'} | {'是' if r['success'] else '否'} | "
              f"{r['grip_detect']} | {r['dz']*100:.1f} | {r['n_contacts']} | {r['contact_dist_med_mm']} | {r['contact_dist_max_mm']} |")
    for kind in src:
        rr = [r for r in rows if r["collision"] == kind]
        print(kind, len(rr), "改前", sum(r["before_success"] for r in rr), "改後", sum(r["success"] for r in rr))
    print("總計", len(rows), "改前", sum(r["before_success"] for r in rows), "改後", sum(r["success"] for r in rows))


if __name__ == "__main__":
    main()
