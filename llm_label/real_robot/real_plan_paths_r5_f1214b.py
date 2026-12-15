#!/usr/bin/python3
"""real_plan_paths_r5_f1214b.py — f1214b 版（2026-12-14）：X／桌面／內參讀 runs/calib/current_3090_f1214b.json、ψ/d 讀 board_center_f1214b.json、MoveIt 用 planning_realcam_f1214b_nodup_launch.py；metadata 加內參 K、dist。f1210h 版不動。
原說明：real_plan_paths_r5_f1210h.py — f1210h 版（2026-12-10）：ψ/d＝板子中心（board_center_f1210h.json）、HOME 底座＝ψ−180、工作空間球中心 z＝TABLE_Z、
  MoveIt 用 planning_realcam_f1210h_nodup_launch.py（新 X＋桌面 z 1.553 cm）。v1 不動。
原說明：real_plan_paths_r5.py — R5-2：以 real_r5_radius_search 選定的 12 視角關節為目標，用 MoveIt 規劃 HOME→12 視角（A-4 順序）→HOME 的路徑（使用者 2026-12-10「可以實機跑看看」）。★ 新檔。
- 目標：--targets（radius_fixed_*.json 的 final[].q_deg；順序＝A-4 路徑順序）；場景中心 d＝其 summary.d、底座方位 135°。
- 場景：URDF ur5e_2f140_realcam_nodup（桌面、實機相機方塊）＋工作空間球 r 0.35（中心＝場景中心、z 0；base_link 座標＝Rz(π)·DH base）。
- HOME＝模擬 HOME 底座 −45°（[−45,−90,90,−90,−90,0]）；先 /check_state_validity，碰撞就 raise（不自動換）。
- 規劃：沿用 A-4 plan_viewpoint_paths.plan_segment（planning_bridge，OMPL，vel/acc 0.2）；段失敗就經 HOME 繞道；再失敗 raise。
- 逐段驗證：每段每個 waypoint 都再呼叫 /check_state_validity（OMPL 已檢查，這是獨立複核），任一無效 raise。
輸出：--out json（已存在 raise）：metadata＋views＋paths（同 A-4 格式），pan 用 MoveIt 原值（−180～180 附近）；實機執行端再換到目前底座角的等價圈。
需先開 planning_realcam_nodup_launch.py。用法：/usr/bin/python3 llm_label/real_robot/real_plan_paths_r5.py --targets llm_label/real_robot/runs/r5/radius_fixed_58.json --out llm_label/real_robot/runs/r5/planned_paths_real_r058.json
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "controllers" / "ycb_viewpoint_validator"))

J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
CUR = json.loads((HERE / "runs" / "calib" / "current_3090_f1214b.json").read_text())
WS_R, TABLE_Z = 0.35, CUR["table"]["table_z_m"]
BC = json.loads((HERE / "runs" / "r5" / "board_center_f1214b.json").read_text()); PSI = BC["psi_deg"]
HOME_DEG = [round(PSI - 180.0, 4), -90.0, 90.0, -90.0, -90.0, 0.0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--targets", required=True); ap.add_argument("--home-lean", type=float, default=8.0, help="HOME 往後仰：肩 −90−δ、腕1 −90+δ（法蘭仍朝下）；δ=0 時 f1210h 中心下指尖進球 3.9 cm，FK 二分得 δ≥7.0° 離球 3 cm，取 8"); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); HOME_DEG[1] = -90.0 - a.home_lean; HOME_DEG[3] = -90.0 + a.home_lean
    if out.exists():
        raise FileExistsError(out)
    T = json.loads(Path(a.targets).read_text()); d = T["summary"]["d"]; r_cam = T["summary"]["r"]
    if not all(f["ok"] for f in T["final"]):
        raise RuntimeError("targets 內有不可用視角")
    import rclpy
    from rclpy.node import Node
    from moveit_msgs.srv import GetStateValidity
    from moveit_msgs.msg import RobotState
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    import plan_viewpoint_paths as A4
    rclpy.init(); nd = Node("real_plan_paths_r5")
    v_cli = nd.create_client(GetStateValidity, "/check_state_validity")
    if not v_cli.wait_for_service(timeout_sec=20):
        raise RuntimeError("move_group 沒開")

    def valid(q):
        rq = GetStateValidity.Request(); rq.group_name = "ur5e_arm"; rq.robot_state = RobotState(joint_state=JointState(name=J, position=[float(v) for v in q]))
        f = v_cli.call_async(rq); rclpy.spin_until_future_complete(nd, f, timeout_sec=30); r = f.result()
        if r is None:
            raise RuntimeError("check_state_validity 逾時")
        return bool(r.valid), sorted({f"{c.contact_body_1}↔{c.contact_body_2}" for c in r.contacts})

    psi = math.radians(PSI); ctr_bl = [-d * math.cos(psi), -d * math.sin(psi), TABLE_Z]
    col = [dict(id="ycb_workspace_sphere", shape="sphere", size=[WS_R * 2], position=ctr_bl)]
    pub = nd.create_publisher(String, "/ur5e/plan_request", 10); js_pub = nd.create_publisher(JointState, "/joint_states", 10)
    store = A4.LatestResult(); nd.create_subscription(String, "/ur5e/plan_result", store.callback, 10)
    home = [math.radians(v) for v in HOME_DEG]
    t0 = time.time()
    while time.time() - t0 < 3.0:
        A4.publish_joint_state(nd, js_pub, home)
    # 先送一段 HOME→HOME 讓 bridge 把工作空間球放進場景，再檢查 HOME
    A4.plan_segment(nd, pub, js_pub, store, "home", home, "home0", home, 0.2, 0.2, col)
    hv, hc = valid(home)
    print(f"HOME {HOME_DEG}：{'有效' if hv else '碰撞 ' + str(hc)}", flush=True)
    if not hv:
        raise RuntimeError(f"HOME 碰撞 {hc}")
    views = T["final"]
    ids = ["home"] + [v["id"] for v in views] + ["home"]
    qs = [home] + [[math.radians(x) for x in v["q_deg"]] for v in views] + [home]
    paths = []; cur = home; nchk = 0
    for i in range(len(ids) - 1):
        tgt = qs[i + 1]
        wps, ok = A4.plan_segment(nd, pub, js_pub, store, ids[i], cur, ids[i + 1], tgt, 0.2, 0.2, col)
        via = False
        if not ok and "home" not in (ids[i], ids[i + 1]):
            w1, ok1 = A4.plan_segment(nd, pub, js_pub, store, ids[i], cur, "home", home, 0.2, 0.2, col)
            w2, ok2 = A4.plan_segment(nd, pub, js_pub, store, "home", w1[-1]["positions"], ids[i + 1], tgt, 0.2, 0.2, col) if ok1 else ([], False)
            wps, ok, via = w1 + w2, ok1 and ok2, True
        if not ok:
            raise RuntimeError(f"{ids[i]}→{ids[i + 1]} 規劃失敗")
        for w in wps:
            v, c = valid(w["positions"]); nchk += 1
            if not v:
                raise RuntimeError(f"{ids[i]}→{ids[i + 1]} waypoint 碰撞 {c}")
        end_err = max(abs(x - y) for x, y in zip(wps[-1]["positions"], tgt))
        if end_err > math.radians(0.1):
            raise RuntimeError(f"{ids[i]}→{ids[i + 1]} 終點與目標差 {math.degrees(end_err):.3f}°")
        paths.append(dict(from_id=ids[i], to_id=ids[i + 1], via_home=via, waypoints=wps)); cur = wps[-1]["positions"]
        span = max(max(abs(math.degrees(w["positions"][k] - wps[0]["positions"][k])) for w in wps) for k in range(6))
        print(f"  {ids[i]}→{ids[i + 1]}：{len(wps)} 點、{wps[-1]['time_from_start']:.1f} s（vel 0.2）、最大關節行程 {span:.0f}°{'、經 HOME' if via else ''}", flush=True)
    meta = dict(script="llm_label/real_robot/real_plan_paths_r5_f1214b.py", board_center="runs/r5/board_center_f1214b.json", table_z=TABLE_Z, X_t=[-0.032857, -0.059851, 0.069099], X_rpy=[-0.000294, 0.007379, -0.002809], calib="runs/calib/current_3090_f1214b.json", X_flange_cam=CUR["X_flange_cam"], K=CUR["K"], dist=CUR["dist"], intr_path=CUR["intr_path"], spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R5_empty_table.md",
                built=datetime.datetime.now().isoformat(timespec="seconds"), targets=a.targets, targets_sha=hashlib.sha256(Path(a.targets).read_bytes()).hexdigest()[:16],
                d_m=d, r_cam_m=r_cam, psi_deg=PSI, ws_r=WS_R, scene_center_base_link=ctr_bl, home_deg=HOME_DEG, waypoints_rechecked=nchk,
                urdf="llm_label/moveit/ur5e_2f140_realcam_f1214b_nodup.urdf.xacro", argv=sys.argv)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(metadata=meta, views=[dict(id=v["id"], name=v["name"], q_deg=v["q_deg"]) for v in views], paths=paths), indent=1, ensure_ascii=False))
    print(f"→ {out}（waypoint 複核 {nchk} 個全有效）"); rclpy.shutdown()


if __name__ == "__main__":
    main()
