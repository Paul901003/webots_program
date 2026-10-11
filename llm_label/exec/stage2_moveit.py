#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""stage2_moveit.py — 執行第 2 階段：用 MoveIt（現有 planning bridge）規劃高階步之間的關節空間移動

使用者 2026-10-12 確認的規格：
  移動段（起訖關節取自 stage1b.json）：
    T1：Webots home（ycb_supervisor_four_view_multi.HOME_POSE_DEG = [0,-90,90,-90,-90,0]）→ 第 1 步預備點
    T(i)：第 i−1 步 lift 直線終點 → 第 i 步預備點
  碰撞物：GT 網格（annotations actual 擺位）世界 AABB 盒，id = O<n>，位置換到底座座標（世界 − ROBOT_BASE (−0.4,0,0)，
    同 plan_viewpoint_paths.py）；桌面由 URDF 內建。夾在手上的物體不放（bridge 不支援附著物 → 其碰撞不檢查，限制）。
    bridge 只會 ADD（同 id 取代）、不會 REMOVE → 「移除」以同 id、0.001 m 方塊、置於 z = −1 m 實作（記入 build_meta）。
    已放下的物體用其新位置（stage1b 的 release_tcp 平移量平移 AABB）。
  直線段（descend/lift）不送 MoveIt，留第 3 階段 Webots 判斷（限制）。
  --only N：只規劃前 N 段（先檢查再擴大）。
  通訊：controllers/ycb_supervisor_ros2_test/ros2_bridge_utils（python3.12 子行程 ↔ /ur5e/plan_request、/ur5e/plan_result）；
    需先 `ros2 launch ur5e_2f140_planning planning_bridge_launch.py`，且本程式需在已 source ROS2 的 shell 執行。
輸出：data/eval/llm_label_exec_stkb3/<scene>/O<t>/stage2_moveit.json（已存在則 raise）
用法：llm_label/exec/stage2_moveit.py stkb3_scene0001 0 [--only 1]
"""
import argparse
import datetime
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1_poses_ik as S1                  # noqa: E402
sys.path.insert(0, str(S1.REPO / "controllers" / "ycb_supervisor_ros2_test"))
import ros2_bridge_utils as RB                # noqa: E402

EM = S1.EM
HOME_DEG = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
BASE = np.array([-0.4, 0.0, 0.0])
GONE = dict(size=[0.001, 0.001, 0.001], position=[0.0, 0.0, -1.0])


def wait_ready(line_queue, proc, timeout=90.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"bridge 子行程結束：{proc.stderr.read()}")
        try:
            line = line_queue.get(timeout=1.0)
        except Exception:
            continue
        if line is None:
            raise RuntimeError("bridge stdout 關閉")
        if line == "READY":
            return
        print(f"[Bridge] {line}", flush=True)
    raise TimeoutError("bridge 未在時限內 READY")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene"); ap.add_argument("target", type=int)
    ap.add_argument("--only", type=int, default=None)
    a = ap.parse_args()
    d1 = S1.OUT_ROOT / a.scene / f"O{a.target}"
    out = d1 / "stage2_moveit.json"
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")
    s1b = json.loads((d1 / "stage1b.json").read_text())
    if not s1b["all_ok"]:
        raise ValueError("stage1b 未全通過")

    sg = json.loads((S1.SG_ROOT / a.scene / "scene_graph.json").read_text())
    names = [n["name"] for n in sg["nodes"]]
    ann = json.loads((S1.label_dir(a.scene) / "actual" / "annotations.json").read_text())
    objs = {o["name"]: o for o in ann["images"][0]["objects"]}
    aabb = {}
    for i, nm in enumerate(names):
        m = EM.load_mesh(nm); o = objs[nm]
        R = EM.aa_to_mat(o.get("rotation_axis_angle", [0, 1, 0, 0])[:3], o.get("rotation_axis_angle", [0, 1, 0, 0])[3])
        V = (m.vertices - EM.ycb_center(nm)) @ R.T + np.asarray(o["position_m"], float)
        aabb[i] = (V.min(0), V.max(0))

    def box(i, shift=np.zeros(3)):
        lo, hi = aabb[i]
        return dict(id=f"O{i}", shape="box", size=(hi - lo).tolist(),
                    position=((lo + hi) / 2 + shift - BASE).tolist())

    # 各移動段：起訖關節 + 碰撞物
    segs, q_from, held, moved = [], HOME_DEG, None, {}
    for st in s1b["steps"]:
        act, x = st["action"]["action"], int(st["action"]["target"][1:])
        cos = []
        for i in range(len(names)):
            if i == held:
                cos.append(dict(id=f"O{i}", shape="box", **GONE))
            else:
                cos.append(box(i, moved.get(i, np.zeros(3))))
        segs.append(dict(name=f"T{len(segs) + 1}", before=f"{act}(O{x})", q_from=list(q_from),
                         q_to=st["prep_ik"]["joint_deg"], held=None if held is None else f"O{held}", collision_objects=cos))
        if act == "pick":
            held = x
        else:
            moved[x] = np.array(st["info"]["release_tcp"]) - np.array(sg["nodes"][x]["centroid_m"])
            held = None
        q_from = st["lift_line"]["q_end"]
    if a.only:
        segs = segs[:a.only]

    proc, lq = RB.launch_ros2_bridge()
    if proc is None:
        raise RuntimeError("無法啟動 bridge 子行程")
    try:
        wait_ready(lq, proc)
        for sgm in segs:
            t0 = time.time()
            r = RB.request_plan(proc, lq, [math.radians(v) for v in sgm["q_from"]],
                                [math.radians(v) for v in sgm["q_to"]], sgm["collision_objects"], timeout=70.0)
            sgm["elapsed_s"] = round(time.time() - t0, 1)
            if r is None:
                sgm.update(success=False, error="no result (timeout/closed)", n_waypoints=0)
            else:
                sgm.update(success=bool(r.get("success")), error=r.get("error", ""),
                           n_waypoints=len(r.get("waypoints", [])), waypoints_rad=r.get("waypoints", []))
            print(f"{sgm['name']} ({sgm['before']}, held={sgm['held']}): success={sgm['success']} "
                  f"waypoints={sgm['n_waypoints']} err={sgm['error']!r} {sgm['elapsed_s']}s", flush=True)
    finally:
        RB.stop_ros2_bridge(proc)
    out.write_text(json.dumps(dict(scene=a.scene, target=a.target, segments=segs, only=a.only,
                                   build_meta=dict(script="llm_label/exec/stage2_moveit.py",
                                                   built=datetime.datetime.now().isoformat(timespec="seconds"),
                                                   home_deg=HOME_DEG, base=BASE.tolist(),
                                                   remove_hack=GONE, collision="GT mesh world AABB boxes",
                                                   held_object_collision="not modeled",
                                                   cartesian_lines="not planned by MoveIt (stage 3)")),
                              indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
