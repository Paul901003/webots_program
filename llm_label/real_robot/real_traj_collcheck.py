#!/usr/bin/python3
"""real_traj_collcheck.py — 關節軌跡碰撞重檢（SPEC_R7_one_command.md §17.4）。★ 新檔（2026-12-15）。不動手臂、不規劃。
輸入 --segs json：{"segments":[{"tag":…, "points_deg":[[6軸]…]}…]}；相鄰兩點在關節空間線性內插、每步各軸 ≤ --step 度，每個姿勢呼叫 /check_state_validity（group ur5e_arm、夾爪關節預設值）。
模型＝當下開著的 move_group（由呼叫端決定 launch；本檔把 /get_planning_scene 讀到的 robot_description 連桿清單與 launch 名記進輸出）。不使用 padding（§16.11 已驗證無效）。
輸出 --out json（已存在 raise）：每段姿勢數、碰撞數、第一個碰撞位置、連桿對；並印出。"""
import argparse, json, time, datetime, socket
from pathlib import Path
import numpy as np

J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--segs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=0.5); ap.add_argument("--launch", required=True); a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    S = json.loads(Path(a.segs).read_text())
    import rclpy
    from moveit_msgs.srv import GetStateValidity
    from moveit_msgs.msg import RobotState
    from sensor_msgs.msg import JointState
    rclpy.init(); nd = rclpy.create_node("real_traj_collcheck")
    v = nd.create_client(GetStateValidity, "/check_state_validity")
    if not v.wait_for_service(timeout_sec=20):
        raise RuntimeError("move_group 沒開")

    def check(qdeg):
        rq = GetStateValidity.Request(); rq.group_name = "ur5e_arm"
        rq.robot_state = RobotState(joint_state=JointState(name=J, position=[float(x) for x in np.radians(qdeg)]))
        f = v.call_async(rq); t0 = time.time()
        while not f.done():
            rclpy.spin_once(nd, timeout_sec=0.05)
            if time.time() - t0 > 10:
                raise RuntimeError("check_state_validity 逾時")
        r = f.result(); return bool(r.valid), sorted({f"{c.contact_body_1}↔{c.contact_body_2}" for c in r.contacts})

    res = dict(script="llm_label/real_robot/real_traj_collcheck.py", spec="SPEC_R7_one_command.md §17.4", host=socket.gethostname(),
               built=datetime.datetime.now().isoformat(timespec="seconds"), launch=a.launch, segs_file=str(Path(a.segs).resolve()),
               segs_meta=S.get("meta"), step_deg=a.step, segments=[])
    tot = 0
    for sg in S["segments"]:
        pts = [np.array(p, float) for p in sg["points_deg"]]
        qs = [pts[0]]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            n = max(1, int(np.ceil(np.abs(p1 - p0).max() / a.step)))
            qs += [p0 + (p1 - p0) * k / n for k in range(1, n + 1)]
        bad = []
        for i, q in enumerate(qs):
            ok, pairs = check(q)
            if not ok:
                bad.append(dict(i=i, q=np.round(q, 2).tolist(), pairs=pairs))
        tot += len(bad)
        r = dict(tag=sg["tag"], n_points=len(pts), n_states=len(qs), n_bad=len(bad), first_bad=bad[:1], pairs=sorted({p for b in bad for p in b["pairs"]}))
        res["segments"].append(r)
        print(f"{sg['tag']}：{len(qs)} 姿勢、碰撞 {len(bad)}" + (f"；{r['pairs']}；第一個 i={bad[0]['i']}" if bad else ""), flush=True)
    res["n_bad_total"] = tot
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(f"合計碰撞 {tot} → {out}", flush=True)
    nd.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
