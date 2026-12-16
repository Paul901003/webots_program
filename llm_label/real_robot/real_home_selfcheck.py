#!/usr/bin/python3
"""real_home_selfcheck.py — 檢查 real_safe_home_v4 的回 HOME 路線會不會自碰撞或撞桌（2026-12-15，使用者要插相機前先回 HOME）。★ 新檔。不動手臂。
輸入：--wp 各路點 6 軸（度，含起點；＝real_safe_home_v4 --dry 印的「目前」＋各段目標）。v4 用 movej＝關節空間直線 → 每段在關節空間線性內插，每步各軸 ≤ --step 度。
每個內插姿勢呼叫 move_group /check_state_validity（MoveIt 模型＝planning_realcam_f1214b_nodup_launch.py：ur5e＋2F-140（手指在預設角）＋D435 保守方塊 130×35×35 mm＋桌面 box；
  ⚠ 相機支架未建模；工作空間球不加）。先以 padding 0 檢查，再把所有手臂連桿 padding 設 --pad（預設 0.02 m）再檢查一次 → 得知是否留有 ≥ pad 的餘裕。
輸出：--out json（已存在 raise）＋印出每段結果、碰撞的連桿對。需先開 move_group（本檔不開）。
用法：/usr/bin/python3 real_home_selfcheck.py --wp=78.09,-108.24,... --wp=78.09,-90,... ...（每點一個 --wp=，負號開頭須用等號）--out runs/home_check/<名>.json"""
import argparse, json, sys, time, datetime, socket
from pathlib import Path
import numpy as np

J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--wp", action="append", required=True); ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--pad", type=float, default=0.02); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    wp = [np.array([float(x) for x in s.split(",")]) for s in a.wp]
    if any(len(w) != 6 for w in wp) or len(wp) < 2:
        raise SystemExit("--wp 每個要 6 軸、至少 2 個")
    import rclpy
    from moveit_msgs.srv import GetStateValidity, ApplyPlanningScene, GetPlanningScene
    from moveit_msgs.msg import RobotState, PlanningScene, LinkPadding, PlanningSceneComponents
    from sensor_msgs.msg import JointState
    rclpy.init(); nd = rclpy.create_node("real_home_selfcheck")
    v = nd.create_client(GetStateValidity, "/check_state_validity"); s = nd.create_client(ApplyPlanningScene, "/apply_planning_scene")
    g = nd.create_client(GetPlanningScene, "/get_planning_scene")
    for c in (v, s, g):
        if not c.wait_for_service(timeout_sec=20):
            raise RuntimeError("move_group 沒開")

    def call(cli, rq):
        f = cli.call_async(rq); t0 = time.time()
        while not f.done():
            rclpy.spin_once(nd, timeout_sec=0.05)
            if time.time() - t0 > 10:
                raise RuntimeError("服務逾時")
        return f.result()

    rq = GetPlanningScene.Request(); rq.components.components = PlanningSceneComponents.LINK_PADDING_AND_SCALING
    links = [p.link_name for p in call(g, rq).scene.link_padding]
    arm_links = [l for l in links if l not in ("table_link", "world")]

    def set_pad(p):
        ps = PlanningScene(); ps.is_diff = True; ps.robot_state.is_diff = True
        ps.link_padding = [LinkPadding(link_name=l, padding=float(p)) for l in arm_links]
        r = call(s, ApplyPlanningScene.Request(scene=ps))
        if not r.success:
            raise RuntimeError("設 padding 失敗")

    def check(qdeg):
        rq = GetStateValidity.Request(); rq.group_name = "ur5e_arm"
        rq.robot_state = RobotState(joint_state=JointState(name=J, position=[float(x) for x in np.radians(qdeg)]))
        r = call(v, rq); return bool(r.valid), sorted({f"{c.contact_body_1}↔{c.contact_body_2}" for c in r.contacts})

    res = dict(script="llm_label/real_robot/real_home_selfcheck.py", host=socket.gethostname(), built=datetime.datetime.now().isoformat(timespec="seconds"),
               model="llm_label/moveit/planning_realcam_f1214b_nodup_launch.py（相機支架未建模）", waypoints_deg=[w.tolist() for w in wp], step_deg=a.step,
               padded_links=arm_links, segments=[])
    for pad in (0.0, a.pad):
        set_pad(pad)
        for i in range(len(wp) - 1):
            q0, q1 = wp[i], wp[i + 1]; n = max(1, int(np.ceil(np.abs(q1 - q0).max() / a.step)))
            bad = []
            for k in range(n + 1):
                q = q0 + (q1 - q0) * k / n; ok, pairs = check(q)
                if not ok:
                    bad.append(dict(frac=round(k / n, 3), q=np.round(q, 2).tolist(), pairs=pairs))
            res["segments"].append(dict(pad_m=pad, seg=i + 1, n_states=n + 1, n_bad=len(bad), first_bad=bad[:1], pairs=sorted({p for b in bad for p in b["pairs"]})))
            print(f"padding {pad:.2f} m 段 {i + 1}：{n + 1} 個姿勢、碰撞 {len(bad)}" + (f"；連桿對 {res['segments'][-1]['pairs']}；第一個在 {bad[0]['frac']}" if bad else ""), flush=True)
    set_pad(0.0)
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1, ensure_ascii=False)); print("→", out)
    nd.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
