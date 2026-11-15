#!/usr/bin/python3
"""scene_settle_check.py — 規劃任務物理模擬前置：整場生成後靜置，量物體離 annotations 位姿多遠（2026-11-13 使用者「B」「好」）。
目的：annotations（拍攝資料集靜置結果，原 _make_vrml 碰撞體）＝MoveIt 規劃時的物體位姿（exec/faithful.py scene_meshes）。
  換最終碰撞體（collision_select.json：obb／mbox）後疊放高度可能不同，生成後會掉落/重新沉澱 → 與規劃場景不一致（待驗證假設，本檔量它）。
場景：data/eval/llm_label_plan_sp_p1_qwen14b_v3_remote 中至少 1 題 correct 的場景（171 場）。
位姿：data/labels/stkb/<n>/<scene>/actual/annotations.json images[0].objects 的 position_m、rotation_axis_angle（z 照給，不套半高放下）。
碰撞體兩組（同一場依序跑）：
  orig ＝ 全部原 _make_vrml 碰撞體（對照組；annotations 即此設定下靜置結果，偏移應≈0，否則生成方式與資料集不同）
  final＝ collision_select.json 的 24 物體用 obb/mbox，其餘原碰撞體（同 grasp_phys_final.json）
手臂：開始前經 ROS2 送 HOME（同 grasp_phys_ros2.py 第 161 行）並斷言各關節離 HOME < 0.5°；
  （2026-11-13 試跑 5 場：手臂停在啟動姿態（各關節≈0、水平伸直），原碰撞體對照組 cracker_box 翻 90°、堆疊物偏 2–4 cm → 加此步驟後重量）。
流程：FAST 模式；spawn_scene → wait 1.5 s（資料集 SCENE_SETTLE_SEC，ycb_supervisor_four_view_multi.py:60）讀位姿 → 再 wait 3 s 讀位姿（看是否仍在動）→ remove_scene。
量：每物體 位置偏移 |p − p_ann|（cm）、旋轉變化角 angle(R_annᵀ R)（度），兩個時間點各一。
前置：llm_label/ros2/grasp_webots_launch.py 在跑（llm_label_grasp_sup 需含 spawn_scene，2026-11-13 版）。
輸出：同資料夾 scene_settle_check.json（--out 可改）；stdout 每場一行。--scenes 只跑指定場；--limit N 只跑前 N 場。
"""
import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import rclpy  # noqa: E402
from grasp_phys_ros2 import G, HOME, J, N, Sup  # noqa: E402

PLAN_ROOT = REPO / "data" / "eval" / "llm_label_plan_sp_p1_qwen14b_v3_remote"
SETTLE, EXTRA = 1.5, 3.0


def aa_mat(a):
    ax = np.array(a[:3], float); n = np.linalg.norm(ax); th = float(a[3])
    if n < 1e-12 or abs(th) < 1e-12:
        return np.eye(3)
    k = ax / n; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def diff(ann, got):
    p0 = np.array(ann["position_m"], float); R0 = aa_mat(ann["rotation_axis_angle"])
    p = np.array(got["pos"], float); R = np.array(got["rot"], float).reshape(3, 3)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R0.T @ R) - 1) / 2))))
    return dict(d_cm=round(float(np.linalg.norm(p - p0)) * 100, 3), dz_cm=round(float(p[2] - p0[2]) * 100, 3), rot_deg=round(ang, 3),
                pos=[round(v, 5) for v in p.tolist()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*"); ap.add_argument("--limit", type=int); ap.add_argument("--out", default="scene_settle_check.json")
    a = ap.parse_args()
    sel = json.loads((HERE / "collision_select.json").read_text())["collision"]
    scenes = []
    for f in sorted(glob.glob(str(PLAN_ROOT / "*" / "plans.json"))):
        d = json.loads(Path(f).read_text())
        if any(t["correct"] for t in d["tasks"]):
            scenes.append(d["scene"])
    if len(scenes) != 171:
        raise RuntimeError(f"場景數 {len(scenes)} != 171")
    if a.scenes:
        if set(a.scenes) - set(scenes):
            raise RuntimeError(f"不在 171 場內：{set(a.scenes) - set(scenes)}")
        scenes = [s for s in scenes if s in a.scenes]
    scenes = scenes[:a.limit] if a.limit else scenes
    out_p = HERE / a.out   # a.out 為絕對路徑時即該路徑
    if out_p.exists():
        raise RuntimeError(f"{out_p} 已存在")
    rclpy.init(); nd = N()
    for ac in (nd.arm, nd.grip):
        if not ac.wait_for_server(timeout_sec=30):
            sys.exit("找不到 follow_joint_trajectory action")
    nd.run(nd.grip, G, [[0.0, 0.0]], [1.0]); nd.run(nd.arm, J, [[math.radians(v) for v in HOME]], [3.0]); nd.wait(0.5)
    js = dict(zip(nd.js.name, nd.js.position)); q_arm = [math.degrees(js[j]) for j in J]
    if max(abs(a_ - b_) for a_, b_ in zip(q_arm, HOME)) > 0.5:
        raise RuntimeError(f"手臂未到 HOME：{q_arm}")
    print("手臂 HOME：", [round(v, 2) for v in q_arm], flush=True)
    sup = Sup(); sup.cmd(cmd="mode", fast=True); rows = []
    try:
        for i, sc in enumerate(scenes):
            n = sc.split("_")[0][4:]
            ann = json.loads((REPO / "data" / "labels" / "stkb" / n / sc / "actual" / "annotations.json").read_text())["images"][0]["objects"]
            for col in ("orig", "final"):
                objs = []
                for o in ann:
                    x = dict(name=o["name"], position_m=o["position_m"], rotation_axis_angle=o["rotation_axis_angle"])
                    k = sel.get(o["name"]) if col == "final" else None
                    if k is not None and k["kind"] == "obb":
                        x["obb"] = {q: k[q] for q in ("size", "translation", "theta")}
                    elif k is not None:
                        x["mbox"] = k["boxes"]
                    x_kind = "orig" if k is None else k["kind"]
                    objs.append((x, x_kind))
                t0 = time.time()
                sup.cmd(cmd="spawn_scene", objects=[x for x, _ in objs])
                g1 = {o["name"]: o for o in sup.cmd(cmd="wait", sec=SETTLE) and sup.cmd(cmd="scene_poses")["objects"]}
                sup.cmd(cmd="wait", sec=EXTRA)
                g2 = {o["name"]: o for o in sup.cmd(cmd="scene_poses")["objects"]}
                sup.cmd(cmd="remove_scene")
                if set(g1) != {o["name"] for o in ann} or set(g2) != set(g1):
                    raise RuntimeError(f"{sc} {col}：讀回物體不符")
                per = [dict(name=o["name"], collision=kd, ann_pos=o["position_m"], t1=diff(o, g1[o["name"]]), t2=diff(o, g2[o["name"]]))
                       for o, (_, kd) in zip(ann, objs)]
                rows.append(dict(scene=sc, set=col, objects=per, wall=round(time.time() - t0, 2)))
                mx1 = max(p["t1"]["d_cm"] for p in per); mx2 = max(p["t2"]["d_cm"] for p in per)
                print(f"[{i + 1}/{len(scenes)}] {sc} {col:5s} 物體 {len(per)}  最大偏移 1.5s {mx1:.2f} cm / 4.5s {mx2:.2f} cm  "
                      f"最大轉角 1.5s {max(p['t1']['rot_deg'] for p in per):.1f}°  ({rows[-1]['wall']}s)", flush=True)
    finally:
        out_p.write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, plan_root=str(PLAN_ROOT.relative_to(REPO)),
                                                         settle_s=SETTLE, extra_s=EXTRA, arm_deg=[round(v, 3) for v in q_arm], mode="FAST", select="collision_select.json",
                                                         n_scenes=len(scenes), complete=len(rows) == 2 * len(scenes)),
                                         rows=rows), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
