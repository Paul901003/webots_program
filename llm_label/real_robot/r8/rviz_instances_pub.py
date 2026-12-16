#!/usr/bin/python3
"""rviz_instances_pub.py — R8 三維實例＋規劃軌跡發布給 RViz（SPEC_R8_task_menu_viz.md §4.2）。★ 新檔（2026-12-15）。只讀 run。
- /r8/instances（MarkerArray，frame world，每秒重發）：pp_shapes 的 nodeKK.ply（實例 KK＋1）各一色 TRIANGLE_LIST；文字＝LLM 看到的 id（規劃紀錄 ids），
  要搬／放到的實例文字前加「PICK:／PLACE:」並多畫白色 bbox 線框（同 viz_seg_grid 的選法：goal_pred，無解時依最後計畫）。
  座標：pp_shapes 頂點是模擬世界座標；MoveIt／URDF 的 world＝頂點 − REAL_BASE_WORLD（stage1c_moveit.py:162 物體位置＝中心 − BASE，純平移）。
- /joint_states（10 Hz）：循環重播最後一輪 check_o.trajectory（手臂段照 times 內插；夾爪段 finger_from→to 0.5 s；結尾停 1 s），給 robot_state_publisher 畫手臂。
用法（容器內，已 source ROS）：/usr/bin/python3 rviz_instances_pub.py <run>"""
import colorsys, json, struct, sys, time
from pathlib import Path
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

TAG = "occmalisBCEmpdp005p9_drop50"
J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def read_ply(p):
    b = p.read_bytes(); h = b[:b.index(b"end_header\n") + 11].decode(); body = b[len(h):]
    nv = int(h.split("element vertex ")[1].split()[0]); nf = int(h.split("element face ")[1].split()[0])
    if "binary_little_endian" not in h or "property float x" not in h or "property list uchar int vertex_indices" not in h:
        raise RuntimeError(f"{p} 格式非預期")
    V = np.frombuffer(body[:nv * 12], "<f4").reshape(nv, 3).astype(float)
    F = np.frombuffer(body[nv * 12:nv * 12 + nf * 13], np.dtype([("n", "u1"), ("i", "<i4", 3)]))
    if not (F["n"] == 3).all():
        raise RuntimeError(f"{p} 有非三角面")
    return V, F["i"]


def main():
    run = Path(sys.argv[1]).resolve(); M = json.loads((run / "session_meta.json").read_text()); sc = M["scene"]; ev = run / "data" / "eval"
    base = np.array(M["base_world"], float)
    rec = json.loads((ev / "llm_label_plan_formal_pp_bbox_e2e" / sc / f"{M['key'][:16]}.json").read_text())["task"]; ids = rec["ids"]
    if rec.get("goal_pred"):
        pick, place = rec["goal_pred"]
    else:
        fp = rec["final_plan"] or []
        tg = next((s.get("target") for s in fp if s.get("action") == "pick"), None); ds = next((s.get("destination") for s in fp if s.get("action") == "place"), None)
        pick = ids.index(tg) if tg in ids else None; place = ids.index(ds) if ds in ids else None
    shp = ev / f"llm_label_pp_shapes_bbox_{TAG}" / sc
    meshes = [read_ply(shp / f"node{k:02d}.ply") for k in range(len(ids))]
    rclpy.init(); nd = rclpy.create_node("r8_rviz_pub")
    pm = nd.create_publisher(MarkerArray, "/r8/instances", 1); pj = nd.create_publisher(JointState, "/joint_states", 10)
    arr = MarkerArray(); now = nd.get_clock().now().to_msg()
    for k, (V, F) in enumerate(meshes):
        r, g, b = colorsys.hsv_to_rgb((k * 0.618034) % 1, 0.85, 0.95); Vw = V - base
        m = Marker(); m.header.frame_id = "world"; m.header.stamp = now; m.ns = "inst"; m.id = k; m.type = Marker.TRIANGLE_LIST; m.action = Marker.ADD
        m.pose.orientation.w = 1.0; m.scale.x = m.scale.y = m.scale.z = 1.0; m.color = ColorRGBA(r=r, g=g, b=b, a=0.85)
        m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in Vw[F.reshape(-1)]]; arr.markers.append(m)
        lo, hi = Vw.min(0), Vw.max(0); tag = "PICK:" if k == pick else ("PLACE:" if k == place else "")
        t = Marker(); t.header.frame_id = "world"; t.header.stamp = now; t.ns = "label"; t.id = k; t.type = Marker.TEXT_VIEW_FACING
        t.pose.position = Point(x=float((lo[0] + hi[0]) / 2), y=float((lo[1] + hi[1]) / 2), z=float(hi[2] + 0.04)); t.pose.orientation.w = 1.0
        t.scale.z = 0.03; t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0); t.text = tag + ids[k]; arr.markers.append(t)
        if tag:
            c = [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
            e = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
            bx = Marker(); bx.header.frame_id = "world"; bx.header.stamp = now; bx.ns = "goal_box"; bx.id = k; bx.type = Marker.LINE_LIST
            bx.pose.orientation.w = 1.0; bx.scale.x = 0.004; bx.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            bx.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for i, j in e for p in (c[i], c[j])]; arr.markers.append(bx)
    # 規劃文字不放 RViz（實測多字長文字被拆散顯示；規劃在終端與分割圖標題）。標籤不含空白（PICK:<id>）。
    # 軌跡重播
    tr = rec["rounds"][-1]["check_o"].get("trajectory") or []
    frames = []   # (q6 deg, finger rad)
    fing = 0.0
    for s in tr:
        for sg in s["segments"]:
            if sg["kind"] == "gripper":
                for f in np.linspace(sg["finger_from"], sg["finger_to"], 6):
                    frames.append((frames[-1][0] if frames else [0, -90, 90, -90, -90, 0], float(f)))
                fing = float(sg["finger_to"])
            else:
                P = np.array(sg["points"], float); T = np.array(sg["times"], float)
                for tt in np.arange(0, T[-1] + 1e-9, 0.1):
                    frames.append(([float(np.interp(tt, T, P[:, j])) for j in range(6)], fing))
    if frames:
        frames += [frames[-1]] * 10
    print(f"[r8_rviz_pub] 實例 {len(meshes)}、軌跡影格 {len(frames)}、pick={pick} place={place}", flush=True)
    i = 0; last = 0.0
    while rclpy.ok():
        js = JointState(); js.header.stamp = nd.get_clock().now().to_msg()
        q, f = frames[i % len(frames)] if frames else ([0, -90, 90, -90, -90, 0], 0.0)
        js.name = J + ["finger_joint"]; js.position = [float(x) for x in np.radians(q)] + [f]; pj.publish(js); i += 1
        if time.time() - last > 1.0:
            for m in arr.markers:
                m.header.stamp = js.header.stamp
            pm.publish(arr); last = time.time()
        rclpy.spin_once(nd, timeout_sec=0.0); time.sleep(0.1)


if __name__ == "__main__":
    main()
