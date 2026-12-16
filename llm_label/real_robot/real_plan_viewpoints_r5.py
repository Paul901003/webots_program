#!/usr/bin/python3
"""real_plan_viewpoints_r5.py — R5-2：實機 12 視角的關節目標＋MoveIt 碰撞檢查＋視角間路徑（SPEC_R5_empty_table.md §5；使用者 2026-12-10「好」「不能拿掉視角」）。★ 新檔。
純離線（本機 ROS2 Jazzy＋move_group），不連手臂。需先開：
  ros2 launch llm_label/moveit/planning_realcam_nodup_launch.py   （URDF＝ur5e_2f140_realcam_nodup：實機 D435 標定 mount＋保守方塊；nodup 避免 FCL 幽靈手臂）

D1＝(a) 對齊相機位姿：12 視角＝A-4 路徑檔（planned_paths_multi_n12_x+035.json）各段終點關節 → 模擬相機位姿（cam_pose_fk，抄自 e2e_capture.py:57-70，
  2026-12-10 對 e2e_capture 原式以 12 個終點逐點比對，最大差見 SPEC_R5 §5）→ 相對 TARGET 不變搬到實機 world。
實機 world（D2 改為程式定）：場景中心在 UR 底座（DH base）方位 --psi°、水平距離 --d m、z＝0（桌面；current.json 桌面 z −0.0001 m 取 0）；
  world x 軸＝底座→場景中心方向（同模擬：底座在 TARGET 的 −x 方向 d 處）。
IK：UR 標準 DH 解析解（ur_ik_analytic.ik8，最多 8 解）；每解取離「模擬關節＋底座 (psi−180°)」最近的 2π 等價。
碰撞：每個候選解呼叫 move_group /check_state_validity（group ur5e_arm；場景含工作空間球，與 A-4 同：半徑＝cam_r − 0.30、中心＝場景中心 z 0；
  桌面在 URDF）；有效解中取與模擬關節差最小者。12 視角任一沒有有效解 → raise（不拿掉視角，使用者規定）。
座標：MoveIt world＝base_link＝Rz(π)·DH base（ur_macro.xacro base_link↔base 為 π）；啟動時用 /compute_fk 驗 tool0 vs DH fk（≤ 1 mm、≤ 0.1°）。
路徑：沿用 A-4 的 plan_viewpoint_paths.plan_segment（planning_bridge，OMPL，vel/acc 0.2），順序＝A-4 順序；失敗則經實機 HOME 繞道；HOME＝模擬 HOME＋底座 (psi−180°)。
輸出：--out json（已存在 raise）：metadata（world 定義、來源檔 sha）、views（名稱、目標關節、候選解與碰撞接觸）、paths（同 A-4 格式）。
用法：source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash && /usr/bin/python3 llm_label/real_robot/real_plan_viewpoints_r5.py --d 0.65 --psi 135 --out llm_label/real_robot/runs/r5/planned_paths_real_n12_d065.json
"""
import argparse
import datetime
import hashlib
import json
import math
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "controllers" / "ycb_viewpoint_validator"))
import ur_ik_analytic as IK  # noqa: E402

PATHS = REPO / "data" / "viewpoints" / "planned_paths_multi_n12_x+035.json"
SELECTED = REPO / "data" / "viewpoints" / "selected_viewpoints_multi_x+035.json"
CALIB = HERE / "runs" / "calib" / "history" / "full_20261210_170714.json"   # 3090 出廠內參版（本機可能沒有 → 用 X_FALLBACK 並記錄）
X_T = [-0.032305, -0.060980, 0.061214]; X_RPY = [-0.002133, 0.007007, -0.004763]   # 與 realcam xacro 相同
TARGET = np.array([0.35, 0.0, 0.0]); WS_OFFSET = 0.30
SIM_HOME = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
DH_D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]; DH_A = [0, -0.425, -0.3922, 0, 0, 0]; DH_AL = [math.pi / 2, 0, 0, math.pi / 2, -math.pi / 2, 0]


def fk(q):
    T = np.eye(4)
    for i in range(6):
        ct, st, ca, sa = math.cos(q[i]), math.sin(q[i]), math.cos(DH_AL[i]), math.sin(DH_AL[i])
        T = T @ np.array([[ct, -st * ca, st * sa, DH_A[i] * ct], [st, ct * ca, -ct * sa, DH_A[i] * st], [0, sa, ca, DH_D[i]], [0, 0, 0, 1]])
    return T


def _tf(xyz=(0, 0, 0), axis=None, angle=0.0):   # 抄自 e2e_capture.py:57
    T = np.eye(4); T[:3, 3] = xyz
    if axis is not None:
        a = np.asarray(axis, float); a /= np.linalg.norm(a); x, y, z = a; c, s, C = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
        T[:3, :3] = [[c + x*x*C, x*y*C - z*s, x*z*C + y*s], [y*x*C + z*s, c + y*y*C, y*z*C - x*s], [z*x*C - y*s, z*y*C + x*s, c + z*z*C]]
    return T


def cam_pose_fk(j):   # 抄自 e2e_capture.py:64-76（ROBOT_BASE (−0.4,0,0)、SENSOR_OFFSET (0.005,0,0)）
    T = _tf([-0.4, 0.0, 0.0]) @ _tf([0, 0, 0.163]) @ _tf(axis=[0, 0, 1], angle=j[0])
    T = T @ _tf([0, 0.138, 0]) @ _tf(axis=[0, 1, 0], angle=j[1]) @ _tf(axis=[0, 1, 0], angle=math.pi / 2)
    T = T @ _tf([0, -0.131, 0.425]) @ _tf(axis=[0, 1, 0], angle=j[2])
    T = T @ _tf([0, 0, 0.392]) @ _tf(axis=[0, 1, 0], angle=j[3]) @ _tf(axis=[0, 1, 0], angle=math.pi / 2)
    T = T @ _tf([0, 0.127, 0]) @ _tf(axis=[0, 0, 1], angle=j[4])
    T = T @ _tf([0, 0, 0.1]) @ _tf(axis=[0, 1, 0], angle=j[5])
    T = T @ _tf([0, 0.1, 0])
    T = T @ _tf([0, -0.03, 0.1], axis=[0, 0, 1], angle=1.5708)
    T = T @ _tf([0.005, 0.0, 0.0])
    return T


def el_az_name(origin, target):   # 抄自 e2e_capture.py el_az_name
    d = np.asarray(origin, float) - np.asarray(target, float); dist = float(np.linalg.norm(d))
    el = round(math.degrees(math.asin(max(-1.0, min(1.0, d[2] / max(dist, 1e-9))))))
    if el >= 88:
        return "view_el90"
    return f"view_el{el:02d}_az{round(math.degrees(math.atan2(d[1], d[0])) % 360):03d}"


def rpy_mat(r):
    cr, sr, cp, sp, cy, sy = math.cos(r[0]), math.sin(r[0]), math.cos(r[1]), math.sin(r[1]), math.cos(r[2]), math.sin(r[2])
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=float, required=True); ap.add_argument("--psi", type=float, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--no-paths", action="store_true", help="只做 IK＋碰撞檢查，不規劃路徑")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    import rclpy
    from rclpy.node import Node
    from moveit_msgs.srv import GetStateValidity, GetPositionFK, ApplyPlanningScene
    from moveit_msgs.msg import RobotState, PlanningScene, CollisionObject
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    import plan_viewpoint_paths as A4

    X = np.eye(4); X[:3, :3] = rpy_mat(X_RPY); X[:3, 3] = X_T
    psi = math.radians(a.psi)
    Twb = np.eye(4); c, s = math.cos(-psi), math.sin(-psi); Twb[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; Twb[:3, 3] = [0.35 - a.d, 0, 0]
    Rpi = np.diag([-1.0, -1.0, 1.0, 1.0])                     # base_link ← DH base
    ctr_base = np.array([a.d * math.cos(psi), a.d * math.sin(psi), 0.0])
    ctr_bl = (Rpi[:3, :3] @ ctr_base).tolist()
    dpan = psi - math.pi

    P = json.loads(PATHS.read_text()); S = json.loads(SELECTED.read_text())["selected"]
    seq = [seg["to_id"] for seg in P["paths"] if seg["to_id"] != "home"]
    ends = {seg["to_id"]: np.array(seg["waypoints"][-1]["positions"]) for seg in P["paths"] if seg["to_id"] != "home"}
    radius = {i + 1: (v.get("radius_m") or v.get("meta", {}).get("radius_m")) for i, v in enumerate(S)}
    if sorted(seq) != sorted(radius):
        raise RuntimeError(f"路徑 id {seq} 與 selected id {sorted(radius)} 不符")

    rclpy.init(); nd = Node("real_plan_viewpoints_r5")
    v_cli = nd.create_client(GetStateValidity, "/check_state_validity")
    f_cli = nd.create_client(GetPositionFK, "/compute_fk")
    s_cli = nd.create_client(ApplyPlanningScene, "/apply_planning_scene")
    for cl, nm in ((v_cli, "check_state_validity"), (f_cli, "compute_fk"), (s_cli, "apply_planning_scene")):
        if not cl.wait_for_service(timeout_sec=20):
            raise RuntimeError(f"/{nm} 不在：move_group（planning_realcam_nodup_launch.py）沒開？")

    def call(cl, req):
        f = cl.call_async(req); rclpy.spin_until_future_complete(nd, f, timeout_sec=30)
        if f.result() is None:
            raise RuntimeError("服務逾時")
        return f.result()

    def rstate(q):
        rs = RobotState(); rs.joint_state = JointState(name=J, position=[float(v) for v in q]); return rs

    # 1) 驗 tool0 ＝ DH 第 6 座標系、base_link ＝ Rz(π)·base
    rng = np.random.default_rng(0); fk_err = []
    for q in rng.uniform(-math.pi, math.pi, (5, 6)):
        rq = GetPositionFK.Request(); rq.header.frame_id = "base_link"; rq.fk_link_names = ["tool0"]; rq.robot_state = rstate(q)
        ps = call(f_cli, rq).pose_stamped[0].pose
        Tm = Rpi @ fk(q); qw, qx, qy, qz = ps.orientation.w, ps.orientation.x, ps.orientation.y, ps.orientation.z
        Rm = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)], [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                       [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        dp = np.linalg.norm(np.array([ps.position.x, ps.position.y, ps.position.z]) - Tm[:3, 3]) * 1000
        dr = math.degrees(math.acos(max(-1, min(1, (np.trace(Rm.T @ Tm[:3, :3]) - 1) / 2))))
        fk_err.append((round(dp, 3), round(dr, 4)))
    if max(e[0] for e in fk_err) > 1 or max(e[1] for e in fk_err) > 0.1:
        raise RuntimeError(f"MoveIt tool0 與 DH fk 不一致：{fk_err}")
    print(f"FK 對照（MoveIt tool0 vs DH，5 組）mm/° {fk_err}", flush=True)

    def set_sphere(r):
        sc = PlanningScene(); sc.is_diff = True
        co = CollisionObject(); co.header.frame_id = "world"; co.id = "ycb_workspace_sphere"; co.operation = CollisionObject.ADD
        pr = SolidPrimitive(); pr.type = SolidPrimitive.SPHERE; pr.dimensions = [float(r)]
        po = Pose(); po.position.x, po.position.y, po.position.z = ctr_bl; po.orientation.w = 1.0
        co.primitives = [pr]; co.primitive_poses = [po]; sc.world.collision_objects.append(co)
        rq = ApplyPlanningScene.Request(); rq.scene = sc
        if not call(s_cli, rq).success:
            raise RuntimeError("apply_planning_scene 失敗")

    def valid(q):
        rq = GetStateValidity.Request(); rq.group_name = "ur5e_arm"; rq.robot_state = rstate(q)
        r = call(v_cli, rq)
        return bool(r.valid), sorted({f"{c.contact_body_1}↔{c.contact_body_2}" for c in r.contacts})

    # 2) 每視角 IK＋碰撞
    views = []; home = [math.radians(v) for v in SIM_HOME]; home[0] += dpan
    set_sphere(max(radius.values()) - WS_OFFSET)
    hv, hc = valid(home)
    print(f"實機 HOME {np.round(np.degrees(home), 2).tolist()}：{'有效' if hv else '碰撞 ' + str(hc)}", flush=True)
    if not hv and not a.no_paths:
        raise RuntimeError("實機 HOME 碰撞")   # --no-paths（只檢查 IK）時照樣往下檢查各視角，HOME 結果寫進 metadata
    for vid in seq:
        q = ends[vid]; Tw = cam_pose_fk(q); name = el_az_name(Tw[:3, 3], TARGET)
        Rr = np.column_stack([np.cross(-Tw[:3, 2], Tw[:3, 0]), -Tw[:3, 2], Tw[:3, 0]])
        Tc = np.eye(4); Tc[:3, :3] = Rr; Tc[:3, 3] = Tw[:3, 3]
        Tf = np.linalg.inv(Twb) @ Tc @ np.linalg.inv(X)
        seed = q.copy(); seed[0] += dpan
        set_sphere(radius[vid] - WS_OFFSET)
        cands = []
        for sol in IK.ik8(Tf):
            sol = seed + ((sol - seed + math.pi) % (2 * math.pi) - math.pi)
            err = float(np.abs(fk(sol) - Tf).max())
            if err > 1e-9:
                raise RuntimeError(f"{name} IK 驗證失敗 {err}")
            if np.abs(sol).max() > 2 * math.pi:
                cands.append(dict(q_deg=np.round(np.degrees(sol), 3).tolist(), dmax_deg=round(math.degrees(np.abs(sol - seed).max()), 2), valid=False, contacts=["超出 ±360°"])); continue
            ok, ct = valid(sol)
            cands.append(dict(q_deg=np.round(np.degrees(sol), 3).tolist(), dmax_deg=round(math.degrees(np.abs(sol - seed).max()), 2), valid=ok, contacts=ct))
        cands.sort(key=lambda c: c["dmax_deg"]); good = [c for c in cands if c["valid"]]
        views.append(dict(id=vid, name=name, radius_m=radius[vid], sim_q_deg=np.round(np.degrees(q), 3).tolist(), seed_q_deg=np.round(np.degrees(seed), 3).tolist(),
                          candidates=cands, chosen=good[0] if good else None))
        print(f"{name:18s} IK 解 {len(cands)}，有效 {len(good)}" + (f"；選 差 {good[0]['dmax_deg']}° {good[0]['q_deg']}" if good else "；★ 無有效解")
              + "".join(f"\n      {'✓' if c['valid'] else '✗'} 差 {c['dmax_deg']:6.1f}° {c['q_deg']} {c['contacts'][:3]}" for c in cands), flush=True)
    bad = [v["name"] for v in views if v["chosen"] is None]
    meta = dict(script="llm_label/real_robot/real_plan_viewpoints_r5.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R5_empty_table.md",
                built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(), d_m=a.d, psi_deg=a.psi,
                scene_center_base=ctr_base.tolist(), scene_center_base_link=ctr_bl, X_t=X_T, X_rpy=X_RPY, X_source="SPEC_R4 §11 出廠內參版（3090 history/full_20261210_170714.json）",
                urdf="llm_label/moveit/ur5e_2f140_realcam_nodup.urdf.xacro", urdf_sha=sha(REPO / "llm_label/moveit/ur5e_2f140_realcam_nodup.urdf.xacro"),
                sim_paths=str(PATHS.relative_to(REPO)), sim_paths_sha=sha(PATHS), selected=str(SELECTED.relative_to(REPO)), ws_offset=WS_OFFSET,
                real_home_deg=np.round(np.degrees(home), 4).tolist(), real_home_valid=hv, real_home_contacts=hc, fk_check_mm_deg=fk_err, argv=sys.argv)
    res = dict(metadata=meta, views=views, unreachable=bad, paths=[])
    if bad:
        out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(f"✗ 無有效解：{bad} → {out}（未規劃路徑）"); rclpy.shutdown(); sys.exit(1)
    if not a.no_paths:
        pub = nd.create_publisher(String, "/ur5e/plan_request", 10); js_pub = nd.create_publisher(JointState, "/joint_states", 10)
        store = A4.LatestResult(); nd.create_subscription(String, "/ur5e/plan_result", store.callback, 10)
        t0 = time.time()
        while time.time() - t0 < 3.0:
            A4.publish_joint_state(nd, js_pub, home)
        ids = ["home"] + [v["id"] for v in views] + ["home"]
        qs = [home] + [[math.radians(x) for x in v["chosen"]["q_deg"]] for v in views] + [home]
        cur = home
        for i in range(len(ids) - 1):
            r = (radius[ids[i + 1]] if ids[i + 1] != "home" else radius[ids[i]]) - WS_OFFSET
            col = [dict(id="ycb_workspace_sphere", shape="sphere", size=[r * 2], position=ctr_bl)]
            tgt = qs[i + 1]   # 目標用 IK 選定值（已在 ±360° 內），不再 normalize，免得跳到另一個 2π 等價
            wps, ok = A4.plan_segment(nd, pub, js_pub, store, ids[i], cur, ids[i + 1], tgt, 0.2, 0.2, col)
            if not ok and ids[i] != "home" and ids[i + 1] != "home":
                w1, ok1 = A4.plan_segment(nd, pub, js_pub, store, ids[i], cur, "home", home, 0.2, 0.2, col)
                w2, ok2 = (A4.plan_segment(nd, pub, js_pub, store, "home", w1[-1]["positions"], ids[i + 1], tgt, 0.2, 0.2, col) if ok1 else ([], False))
                wps, ok = (w1 + w2, ok1 and ok2)
            if not ok:
                out.parent.mkdir(parents=True, exist_ok=True); res["paths_error"] = f"{ids[i]}→{ids[i + 1]} 規劃失敗"; out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
                raise RuntimeError(res["paths_error"])
            res["paths"].append(dict(from_id=ids[i], to_id=ids[i + 1], waypoints=wps)); cur = wps[-1]["positions"]
            print(f"  路徑 {ids[i]}→{ids[i + 1]}：{len(wps)} 點、{wps[-1]['time_from_start']:.1f} s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"→ {out}"); rclpy.shutdown()


if __name__ == "__main__":
    main()
