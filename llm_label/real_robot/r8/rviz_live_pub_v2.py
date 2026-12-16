#!/usr/bin/python3
"""rviz_live_pub_v2.py — ＝rviz_live_pub.py，差別（★ 新檔 2026-12-16，SPEC_R8c_home_return.md §7.12；v1 不動）：
  (1) 每行 log 前加時間（時:分:秒.毫秒），每階段記「看到檔案」「訊息建好」「第一次送出（當時 /r8/instances 訂閱數）」，另記 RViz 第一次訂閱的時間；
  (2) 第 1 階段標籤改 #k＝實例序號（1 起算，與 viz_seg_grid_v2 --pre 相同；v1 為 0 起算）。
原說明：rviz_live_pub.py — R8d RViz 即時補上（SPEC_R8c_home_return.md §7.3）。★ 新檔（2026-12-16）。rviz_instances_pub.py 不改（只 import 它的 read_ply、TAG、J）。
第 0 s 就可啟動；依檔案出現的順序補畫，不等前面全部完成：
  階段 0（啟動）     ：手臂停在拍照 HOME（環境變數 REAL_HOME_DEG）。
  階段 1（形狀出現） ：<run>/data/eval/llm_label_pp_shapes_bbox_<TAG>/<場>/shapes.json 出現 → 畫各實例（標籤＝節點序號 #k）。
  階段 2（規劃紀錄）：規劃紀錄 json 出現 → 標籤換成 LLM 看到的 id、PICK:／PLACE: 與白框（選法同 rviz_instances_pub）；循環重播最後一輪軌跡＋回家路徑（check_o.home）。
  階段 3（失敗回家）：<run>/home_req/*.plan.json 出現（ok）→ 改重播最新那條回家路徑。
座標同 rviz_instances_pub（頂點 − base_world）。用法（容器內，已 source ROS）：/usr/bin/python3 rviz_live_pub.py <run>"""
import colorsys, datetime, json, os, sys, time
from pathlib import Path
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rviz_instances_pub import read_ply, TAG, J  # noqa: E402

HOME = [float(v) for v in json.loads(os.environ["REAL_HOME_DEG"])]
def log(msg):
    print(f"{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]} [rviz_live] {msg}", flush=True)


EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def frames_of(segs, q0):
    fr, fing = [], 0.0
    for sg in segs:
        if sg["kind"] == "gripper":
            for f in np.linspace(sg["finger_from"], sg["finger_to"], 6):
                fr.append((fr[-1][0] if fr else q0, float(f)))
            fing = float(sg["finger_to"])
        else:
            P = np.array(sg["points"], float); T = np.array(sg["times"], float)
            fr += [([float(np.interp(t, T, P[:, j])) for j in range(6)], fing) for t in np.arange(0, T[-1] + 1e-9, 0.1)]
    return fr + [fr[-1]] * 10 if fr else [(q0, 0.0)]


def markers(meshes, base, labels, pick, place, now):
    arr = MarkerArray()
    for k, (V, F) in enumerate(meshes):
        r, g, b = colorsys.hsv_to_rgb((k * 0.618034) % 1, 0.85, 0.95); Vw = V - base
        m = Marker(); m.header.frame_id = "world"; m.header.stamp = now; m.ns = "inst"; m.id = k; m.type = Marker.TRIANGLE_LIST; m.action = Marker.ADD
        m.pose.orientation.w = 1.0; m.scale.x = m.scale.y = m.scale.z = 1.0; m.color = ColorRGBA(r=r, g=g, b=b, a=0.85)
        m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in Vw[F.reshape(-1)]]; arr.markers.append(m)
        lo, hi = Vw.min(0), Vw.max(0); tag = "PICK:" if k == pick else ("PLACE:" if k == place else "")
        t = Marker(); t.header.frame_id = "world"; t.header.stamp = now; t.ns = "label"; t.id = k; t.type = Marker.TEXT_VIEW_FACING
        t.pose.position = Point(x=float((lo[0] + hi[0]) / 2), y=float((lo[1] + hi[1]) / 2), z=float(hi[2] + 0.04)); t.pose.orientation.w = 1.0
        t.scale.z = 0.03; t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0); t.text = tag + labels[k]; arr.markers.append(t)
        bx = Marker(); bx.header.frame_id = "world"; bx.header.stamp = now; bx.ns = "goal_box"; bx.id = k; bx.type = Marker.LINE_LIST
        bx.pose.orientation.w = 1.0; bx.scale.x = 0.004; bx.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        if tag:
            c = [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
            bx.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for i, j in EDGES for p in (c[i], c[j])]
        else:
            bx.action = Marker.DELETE
        arr.markers.append(bx)
    return arr


def main():
    run = Path(sys.argv[1]).resolve()
    rclpy.init(); nd = rclpy.create_node("r8d_rviz_live")
    pm = nd.create_publisher(MarkerArray, "/r8/instances", 1); pj = nd.create_publisher(JointState, "/joint_states", 10)
    st = dict(phase=0, frames=[(HOME, 0.0)], arr=None, meshes=None, home_seen=set())
    i, last_pub, last_chk = 0, 0.0, 0.0
    log("階段 0：手臂在拍照 HOME"); pend = None; subbed = False
    while rclpy.ok():
        now_t = time.time()
        if now_t - last_chk > 0.5:
            last_chk = now_t
            mp = run / "session_meta.json"
            if st["meshes"] is None and mp.exists():
                M = json.loads(mp.read_text()); sc = M["scene"]; shp = run / "data" / "eval" / f"llm_label_pp_shapes_bbox_{TAG}" / sc
                if (shp / "shapes.json").exists():
                    log("看到 shapes.json")
                    n = len(json.loads((shp / "shapes.json").read_text())["nodes"])
                    st.update(meshes=[read_ply(shp / f"node{k:02d}.ply") for k in range(n)], base=np.array(M["base_world"], float), sc=sc, key=M["key"][:16], phase=1)
                    st["arr"] = markers(st["meshes"], st["base"], [f"#{k + 1}" for k in range(n)], None, None, nd.get_clock().now().to_msg())
                    log(f"階段 1 訊息建好：{n} 個實例"); pend = 1
            if st["phase"] == 1:
                rp = run / "data" / "eval" / "llm_label_plan_formal_pp_bbox_e2e" / st["sc"] / f"{st['key']}.json"
                if rp.exists():
                    log("看到規劃紀錄")
                    rec = json.loads(rp.read_text())["task"]; ids = rec["ids"]
                    if rec.get("goal_pred"):
                        pick, place = rec["goal_pred"]
                    else:
                        fp = rec["final_plan"] or []
                        tg = next((s.get("target") for s in fp if s.get("action") == "pick"), None); ds = next((s.get("destination") for s in fp if s.get("action") == "place"), None)
                        pick = ids.index(tg) if tg in ids else None; place = ids.index(ds) if ds in ids else None
                    st["arr"] = markers(st["meshes"], st["base"], ids, pick, place, nd.get_clock().now().to_msg())
                    co = rec["rounds"][-1]["check_o"]; segs = [g for s in (co.get("trajectory") or []) for g in s["segments"]]
                    if (co.get("home") or {}).get("ok"):
                        segs += co["home"]["traj"]
                    st.update(frames=frames_of(segs, HOME), phase=2); i = 0
                    log(f"階段 2 訊息建好：規劃紀錄（{len(segs)} 段含回家）"); pend = 2
            for f in sorted((run / "home_req").glob("*.plan.json")) if (run / "home_req").is_dir() else []:
                if f.name not in st["home_seen"]:
                    st["home_seen"].add(f.name); r = json.loads(f.read_text())
                    if r.get("ok"):
                        st.update(frames=frames_of(r["traj"], HOME), phase=3); i = 0
                        log(f"階段 3：失敗回家路徑 {f.name}（開始重播）")
        js = JointState(); js.header.stamp = nd.get_clock().now().to_msg(); q, fg = st["frames"][i % len(st["frames"])]
        js.name = J + ["finger_joint"]; js.position = [float(x) for x in np.radians(q)] + [fg]; pj.publish(js); i += 1
        if st["arr"] is not None and now_t - last_pub > 1.0:
            for m in st["arr"].markers:
                m.header.stamp = js.header.stamp
            pm.publish(st["arr"]); last_pub = now_t
            if pend is not None:
                log(f"階段 {pend} 第一次送出（/r8/instances 訂閱數 {pm.get_subscription_count()}）"); pend = None
        if not subbed and pm.get_subscription_count() > 0:
            subbed = True; log("RViz 已訂閱 /r8/instances")
        rclpy.spin_once(nd, timeout_sec=0.0); time.sleep(0.1)


if __name__ == "__main__":
    main()
