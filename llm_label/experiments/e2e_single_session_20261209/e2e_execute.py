#!/usr/bin/python3
"""e2e_execute.py — SPEC_stage3_plan_exec.md 第 15 步：在「已經在 Webots 裡」的場景執行規劃軌跡。★ 新檔（2026-12-09）。
每一步的動作與判定逐行照 task_design_20261115/phys_llm_v5c2_sync.py 的每題迴圈（mode＝pp）：
  手臂段 nd.arm_seg（TIME_SCALE 3）；夾爪關 → detect_grip、記接觸；夾爪開 → 等 OPEN_SETTLE；pick 後抬起檢查（所有物體中 z 上升最多者 ≥ 5 cm，否則 lift_fail 停）；
  最後等 FINAL_SETTLE、讀位姿與接觸追蹤。同步步進（plan_exec_phys_sync：SyncSup manual）、力矩 0.85、FAST 模式（同正式 --fast --lift-check）。
唯一差別：不做 spawn_scene／SETTLE（物體從拍照前就在場景裡）；init 位姿＝執行前當下。
⚠ 位姿、接觸、抬起檢查讀的是 supervisor 真值（評估層，同正式物理）；抬起檢查會決定要不要停，這點與正式物理相同，實機時要換成夾爪感測。
row 欄位同 phys_llm_v5c2_sync.py，可直接給 phys_llm_v5c_report.py 判定。"""
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OLD = REPO / "llm_label" / "experiments" / "sayplan_nl_20261111"
sys.path.insert(0, str(OLD))
import plan_exec_phys_sync as PS   # noqa: E402  (import 即把 grasp_phys_ros2 的 run／wait／detect_grip 換成同步版)
import plan_exec_phys as PE        # noqa: E402
import grasp_phys_ros2 as GP       # noqa: E402
from std_msgs.msg import Float64   # noqa: E402

SEL = json.loads((OLD / "collision_select.json").read_text())["collision"]


def setup(nd_cls=None):
    """建立同步 supervisor 連線、執行用 node、力矩、FAST 模式（同 phys_llm_v5c2_sync.main 開頭）。rclpy 需已 init。"""
    nd = GP.N(); sup = PS.SyncSup()
    tq = nd.create_publisher(Float64, "/ur5e/gripper_torque_limit", 10)
    for ac in (nd.arm, nd.grip):
        if not ac.wait_for_server(timeout_sec=30):
            raise RuntimeError("找不到 follow_joint_trajectory action")
    tq.publish(Float64(data=GP.TORQUE)); nd.wait(0.3)
    sup.cmd(cmd="mode", fast=True)
    return nd, sup, tq


def meta():
    return dict(script="llm_label/experiments/e2e_single_session_20261209/e2e_execute.py", base_script="task_design_20261115/phys_llm_v5c2_sync.py（每題迴圈，去掉 spawn_scene）",
                open_settle_s=PE.OPEN_SETTLE, final_settle_s=PE.FINAL_SETTLE, time_scale=PE.TIME_SCALE, torque=GP.TORQUE, close_pos=GP.CLOSE_POS,
                sync=True, step_s=PS.TS, wall_wait_s=PS.WALL_S, lift_check=True, lift_ok_m=GP.LIFT_OK, mode="FAST", moved_settle=None,
                spawn="無（物體自拍照前即在場景）", select="sayplan_nl_20261111/collision_select.json")


def run(nd, sup, t, rec, names, ann, q_home, plan_root):
    """t＝題目、rec＝規劃紀錄 task（取最後一輪 check_o 軌跡，規則同 phys_llm_v5c2_sync.load_tasks）、names＝GT 世界場景圖節點名（評估用）。"""
    T0 = time.time()
    last = rec["rounds"][-1]; co = last["check_o"]
    unres = rec.get("stage") == "planned_goal_unresolved"
    if not (rec["correct"] or (unres and last["executable"])):
        raise RuntimeError("規劃不正確且非「目標不成立但可執行」，不執行（同正式物理）")
    if unres and [s.get("action") for s in last["plan"]] == ["done"]:
        co = dict(co, trajectory=[])
    elif not (co["feasible"] or (unres and co["fail_kind"] == "goal_not_reached")) or not co.get("trajectory"):
        raise RuntimeError("最後一輪無可行軌跡")

    def poses():
        return {o["name"]: dict(pos=[round(v, 5) for v in o["pos"]], rot=[round(v, 6) for v in o["rot"]]) for o in sup.cmd(cmd="scene_poses")["objects"]}
    p_init = poses()
    sup.cmd(cmd="track_start")
    traj = [dict(s, action="pp:" + s["action"]) for s in co["trajectory"]]
    A, B = names[t["a"]], names[t["b"]]
    if (A, B) != (t["name_a"], t["name_b"]):
        raise RuntimeError("A/B 名稱與題目不符")
    picked, steps, stop = [], [], None
    for s in traj:
        st = dict(step=s["step"], action=s["action"], seg_err=[], grip=None, contacts=None)
        p_before = poses() if s["action"].split(":")[-1].startswith("pick") else None
        for gseg in s["segments"]:
            if gseg["kind"] in ("rrt", "cartesian"):
                st["seg_err"].append(nd.arm_seg(gseg, PE.TIME_SCALE))
            elif gseg["kind"] == "gripper" and gseg["finger_to"] > gseg["finger_from"]:
                nd.trace = []
                nd.run(nd.grip, GP.G, [[GP.CLOSE_POS, GP.CLOSE_POS]], [1.0])
                grip, tg = nd.detect_grip(); nd.trace = None
                cts = sup.cmd(cmd="contacts")
                st.update(grip=grip, grip_wait_s=tg, fingers_closed=nd.fingers(), close_finger_planned=gseg["finger_to"],
                          contacts=dict(robot=cts["robot"], scene=cts["scene"]))
            elif gseg["kind"] == "gripper":
                nd.run(nd.grip, GP.G, [[0.0, 0.0]], [1.0]); sup.cmd(cmd="wait", sec=PE.OPEN_SETTLE)
            else:
                raise RuntimeError(f"未知段落 {gseg['kind']}")
        st.update(poses=poses(), fingers=nd.fingers()); steps.append(st)
        if p_before is not None and not stop:
            x = max(names, key=lambda n: st["poses"][n]["pos"][2] - p_before[n]["pos"][2])
            st["lift_dz"] = round(st["poses"][x]["pos"][2] - p_before[x]["pos"][2], 4); st["lifted_obj"] = x
            if st["lift_dz"] >= GP.LIFT_OK:
                picked.append(x)
            if st["lift_dz"] < GP.LIFT_OK:
                stop = "lift_fail"
        if stop:
            break
    sup.cmd(cmd="wait", sec=PE.FINAL_SETTLE); p_final = poses(); trk = sup.cmd(cmd="track_get")
    return dict(key=t["key"], scene=t["scene"], group=t["group"], cell=t["cell"], rank=t["rank"], type=t["type"], instruction=t["instruction"],
                plan_root=plan_root, mode="pp", a=t["a"], b=t["b"], A=A, B=B, plan=[s["action"] for s in traj], n_steps=len(traj), picked=picked,
                stop=stop, completed=stop is None, moved_settle=None,
                collision={o["name"]: ("orig" if o["name"] not in SEL else SEL[o["name"]]["kind"]) for o in ann},
                ann={o["name"]: dict(pos=o["position_m"], aa=o["rotation_axis_angle"]) for o in ann},
                init=p_init, steps=steps, final=p_final, contacts_last=trk["last"], t_end_sim=trk["t"],
                home_deg=[round(v, 3) for v in q_home], t=round(time.time() - T0, 1))
