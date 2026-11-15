#!/usr/bin/python3
"""plan_exec_phys.py — Qwen 規劃正確計畫的 MoveIt 軌跡經 ROS2 在 Webots 物理執行（2026-11-13 使用者「好」）。
輸入：data/eval/llm_label_plan_sp_p1_qwen14b_v3_remote/<scene>/plans.json 中 correct 的題目（358 題、171 場），
  取最後一輪 rounds[-1].check_o.trajectory（每步 segments：rrt → cartesian 下探 → gripper → cartesian 抬起；角度為度、times 為秒）。
每題：
  1. 移除場景 → 夾爪張開 → 手臂回 HOME，斷言各關節離 HOME < 0.5°（2026-11-13 靜置試跑：手臂停在啟動姿態會掃到物體）。
  2. spawn_scene：annotations（images[0]）位姿，最終碰撞體（collision_select.json 的 obb/mbox，其餘原碰撞體；同 scene_settle_check.py final）；靜置 1.5 s。
  3. 依序執行每步每段（開迴路，不重新規劃）：
     rrt / cartesian → /ur5e/arm_controller，時間 × TIME_SCALE（3，同 grasp_phys_ros2.py）。
     gripper 合（finger_to > finger_from）→ 同 grasp_phys_ros2.py：力矩上限 0.85、下令合到 0.7 rad、detect_grip；非 "object" → 該題停止，記 stop="grip_<判定>"。
     gripper 開（finger_to < finger_from）→ 下令 0.0（1 s），再等 OPEN_SETTLE 1 s。
     「attached」不處理（物體只靠摩擦夾持）。
  4. 每步結束記：整場物體位姿（pos、rot 3×3）、手指角度；合爪時另記 contacts（robot、各物體）。
  5. 最後一步後等 FINAL_SETTLE 1.5 s 記最終位姿 → 移除場景 → 張爪 → HOME（先移除物體再回 HOME，避免回程掃到物體）。
--lift-check（2026-11-13 使用者「沿用」）：合爪判定只記錄、不決定是否停止；每個 pick 步（含抬起段）結束時，被夾物 z 相對該步開始前上升 ≥ 0.05 m
  （LIFT_OK，同 grasp_phys_ros2.py）才算夾起，否則停止該題（stop="lift_fail"；手上無物體，後續放置無意義——我的選擇）。
--traj-src（2026-11-13 使用者「先做a」）：路徑改讀 recheck_qwen_validate.json（加 ValidateSolution 的 move_group 重檢 Qwen 最終計畫的新路徑），
  只執行其中仍 correct 的題；題目設計不夠嚴謹，僅暫時驗證。
成功判定不在本檔：由 plan_exec_phys_report.py 判定。
接觸追蹤（2026-11-13 使用者選 A「接觸」、「重跑就好」）：spawn＋靜置後 track_start，結束時 track_get 存 contacts_last
  （每物體最後一次接觸點非空那一步的整場快照）；張爪後等待改用模擬時間（原 nd.wait 為牆鐘）。
另記每題 A、B、其他被夾物在 scene_settle_check.json（final）是否有移動（偏移 > 0.05 cm 或轉角 > 0.5°），供分組比較。
輸出：--out（預設同資料夾 plan_exec_phys.json；已存在則 raise，除非 --resume）。--tasks scene:i 只跑指定題（i＝該場 tasks 索引）。
"""
import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import rclpy
from std_msgs.msg import Float64

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
from grasp_phys_ros2 import CLOSE_POS, G, HOME, J, N, TORQUE, Sup  # noqa: E402
from grasp_phys_ros2 import LIFT_OK as GP_LIFT_OK  # noqa: E402

PLAN_ROOT = REPO / "data" / "eval" / "llm_label_plan_sp_p1_qwen14b_v3_remote"
SETTLE, OPEN_SETTLE, FINAL_SETTLE, TIME_SCALE = 1.5, 1.0, 1.5, 3.0
MOVED_D_CM, MOVED_ROT = 0.05, 0.5


def load_tasks():
    out = []
    for f in sorted(glob.glob(str(PLAN_ROOT / "*" / "plans.json"))):
        d = json.loads(Path(f).read_text())
        for i, t in enumerate(d["tasks"]):
            if t["correct"]:
                out.append((d["scene"], i, t))
    if len(out) != 358:
        raise RuntimeError(f"正確題數 {len(out)} != 358")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*"); ap.add_argument("--out", default="plan_exec_phys.json"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--lift-check", action="store_true")   # 2026-11-13 使用者「沿用」：夾爪判定只記錄不停止；pick 步結束時被夾物上升 ≥ LIFT_OK（0.05 m，同 grasp_phys_ros2）才算夾起，否則停止（lift_fail）
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--traj-src")   # 2026-11-13 使用者「先做a」：路徑改讀 recheck_qwen_validate.json（ValidateSolution 重檢後的新路徑）；只執行其中仍 correct 的題   # 2026-11-13 使用者「做fast」：FAST 模式（先與 realtime 試跑 4 題比對一致）
    a = ap.parse_args()
    sel = json.loads((HERE / "collision_select.json").read_text())["collision"]
    settle = json.loads((HERE / "scene_settle_check.json").read_text())["rows"]
    moved = {(r["scene"], o["name"]) for r in settle if r["set"] == "final" for o in r["objects"]
             if o["t1"]["d_cm"] > MOVED_D_CM or o["t1"]["rot_deg"] > MOVED_ROT}
    T = load_tasks()
    NEWTRAJ = None
    if a.traj_src:
        rc = json.loads((HERE / a.traj_src).read_text())
        if not rc["build_meta"].get("complete"):
            raise RuntimeError(f"{a.traj_src} 未完成")
        NEWTRAJ = {(r["scene"], r["task_index"]): r["trajectory"] for r in rc["rows"] if r["correct"]}
        T = [x for x in T if (x[0], x[1]) in NEWTRAJ]
    if a.tasks:
        want = [tuple(x.split(":")) for x in a.tasks]; idx = {(s, str(i)): (s, i, t) for s, i, t in T}
        if any(w not in idx for w in want):
            raise RuntimeError(f"不在 358 題內：{[w for w in want if w not in idx]}")
        T = [idx[w] for w in want]
    out_p = HERE / a.out
    rows = json.loads(out_p.read_text())["rows"] if a.resume and out_p.exists() else []
    if out_p.exists() and not a.resume:
        raise RuntimeError(f"{out_p} 已存在")
    done = {(r["scene"], r["task_index"]) for r in rows}
    rclpy.init(); nd = N(); sup = Sup()
    # 2026-11-13 使用者「試試看」：記錄每次送 goal 前／收到結果後的模擬時間（joint_states 時間戳記），查重跑不一致是否來自段落起點不固定
    TIMING = []
    _run0 = nd.run

    def _simt():
        rclpy.spin_once(nd, timeout_sec=0.0)
        return None if nd.js is None else nd.js.header.stamp.sec + nd.js.header.stamp.nanosec * 1e-9

    def _run(ac, names, pts, times):
        t0 = _simt(); e = _run0(ac, names, pts, times); TIMING.append([names[0][:8], round(t0, 3), round(_simt(), 3)]); return e
    nd.run = _run
    tq = nd.create_publisher(Float64, "/ur5e/gripper_torque_limit", 10)
    for ac in (nd.arm, nd.grip):
        if not ac.wait_for_server(timeout_sec=30):
            sys.exit("找不到 follow_joint_trajectory action")
    tq.publish(Float64(data=TORQUE)); nd.wait(0.3)
    sup.cmd(cmd="mode", fast=a.fast)   # 預設 REAL_TIME 同 grasp_phys_ros2.py（launch --mode=realtime，未切 FAST）

    def poses():
        return {o["name"]: dict(pos=[round(v, 5) for v in o["pos"]], rot=[round(v, 6) for v in o["rot"]]) for o in sup.cmd(cmd="scene_poses")["objects"]}

    def home():
        sup.cmd(cmd="remove_scene")
        nd.run(nd.grip, G, [[0.0, 0.0]], [1.0]); nd.run(nd.arm, J, [[math.radians(v) for v in HOME]], [5.0]); nd.wait(0.5)
        js = dict(zip(nd.js.name, nd.js.position)); q = [math.degrees(js[j]) for j in J]
        if max(abs(x - y) for x, y in zip(q, HOME)) > 0.5:
            raise RuntimeError(f"手臂未到 HOME：{q}")
        return q

    try:
        for k, (sc, ti, t) in enumerate(T):
            if (sc, ti) in done:
                continue
            TIMING.clear(); T0 = time.time(); q_home = home()
            n_ = sc.split("_")[0][4:]
            ann = json.loads((REPO / "data" / "labels" / "stkb" / n_ / sc / "actual" / "annotations.json").read_text())["images"][0]["objects"]
            sg = json.loads((REPO / "data" / "eval" / "llm_label_sg_stkb_world" / sc / "scene_graph.json").read_text())
            names = [x["name"] for x in sg["nodes"]]
            if sorted(names) != sorted(o["name"] for o in ann):
                raise RuntimeError(f"{sc}：場景圖與 annotations 物體不符")
            objs = []
            for o in ann:
                x = dict(name=o["name"], position_m=o["position_m"], rotation_axis_angle=o["rotation_axis_angle"]); c = sel.get(o["name"])
                if c is not None and c["kind"] == "obb":
                    x["obb"] = {q: c[q] for q in ("size", "translation", "theta")}
                elif c is not None:
                    x["mbox"] = c["boxes"]
                objs.append(x)
            sup.cmd(cmd="spawn_scene", objects=objs); sup.cmd(cmd="wait", sec=SETTLE); p_init = poses()
            sup.cmd(cmd="track_start")   # 2026-11-13：接觸追蹤（靜止 1 s 後物體被停用、接觸點回空，見 llm_label_grasp_sup track_*）
            traj = t["rounds"][-1]["check_o"]["trajectory"] if NEWTRAJ is None else NEWTRAJ[(sc, ti)]
            A, B = names[t["a"]], names[t["b"]]
            picked = [names[int(s["action"].split("(O")[1].split(")")[0])] for s in traj if s["action"].startswith("pick")]
            steps, stop = [], None
            for s in traj:
                st = dict(step=s["step"], action=s["action"], seg_err=[], grip=None, contacts=None)
                p_before = poses() if (a.lift_check and s["action"].startswith("pick")) else None
                for g in s["segments"]:
                    if g["kind"] in ("rrt", "cartesian"):
                        st["seg_err"].append(nd.arm_seg(g, TIME_SCALE))
                    elif g["kind"] == "gripper" and g["finger_to"] > g["finger_from"]:
                        nd.trace = []
                        nd.run(nd.grip, G, [[CLOSE_POS, CLOSE_POS]], [1.0])
                        grip, tg = nd.detect_grip(); nd.trace = None
                        cts = sup.cmd(cmd="contacts")
                        st.update(grip=grip, grip_wait_s=tg, fingers_closed=nd.fingers(), close_finger_planned=g["finger_to"],
                                  contacts=dict(robot=cts["robot"], scene=cts["scene"]))
                        if grip != "object" and not a.lift_check:
                            stop = f"grip_{grip}"; break
                    elif g["kind"] == "gripper":
                        nd.run(nd.grip, G, [[0.0, 0.0]], [1.0]); sup.cmd(cmd="wait", sec=OPEN_SETTLE)   # 2026-11-13 改模擬時間（原 nd.wait 為牆鐘，FAST 下模擬時間遠超 1 s）
                    else:
                        raise RuntimeError(f"未知段落 {g['kind']}")
                st.update(poses=poses(), fingers=nd.fingers()); steps.append(st)
                if p_before is not None and not stop:
                    x = names[int(s["action"].split("(O")[1].split(")")[0])]
                    st["lift_dz"] = round(st["poses"][x]["pos"][2] - p_before[x]["pos"][2], 4)
                    if st["lift_dz"] < GP_LIFT_OK:
                        stop = "lift_fail"
                if stop:
                    break
            sup.cmd(cmd="wait", sec=FINAL_SETTLE); p_final = poses(); trk = sup.cmd(cmd="track_get")
            rec = dict(scene=sc, task_index=ti, type=t["type"], instruction=t["instruction"], a=t["a"], b=t["b"], A=A, B=B,
                       plan=[s["action"] for s in traj], n_steps=len(traj), picked=picked, stop=stop, completed=stop is None,
                       moved_settle=dict(A=(sc, A) in moved, B=(sc, B) in moved, other_picked=any((sc, p) in moved for p in picked if p != A),
                                         bystander=any((sc, nm) in moved for nm in names if nm not in (A, B) and nm not in picked)),
                       collision={o["name"]: ("orig" if o["name"] not in sel else sel[o["name"]]["kind"]) for o in ann},
                       ann={o["name"]: dict(pos=o["position_m"], aa=o["rotation_axis_angle"]) for o in ann},
                       init=p_init, steps=steps, final=p_final, contacts_last=trk["last"], t_end_sim=trk["t"], timing=list(TIMING), home_deg=[round(v, 3) for v in q_home], t=round(time.time() - T0, 1))
            rows.append(rec)
            print(f"[{k + 1}/{len(T)}] {sc}#{ti} {len(traj)}步 {' '.join(rec['plan'])}  完成={rec['completed']} stop={stop}  "
                  f"夾取判定 {[x['grip'] for x in steps if x['grip']]}  ({rec['t']}s)", flush=True)
            out_p.write_text(json.dumps(dict(build_meta=dict(_meta(len(T), a.fast), lift_check=a.lift_check, lift_ok_m=GP_LIFT_OK, traj_src=a.traj_src), rows=rows), ensure_ascii=False))
        home()
    finally:
        out_p.write_text(json.dumps(dict(build_meta=dict(_meta(len(T), a.fast), lift_check=a.lift_check, lift_ok_m=GP_LIFT_OK, traj_src=a.traj_src), rows=rows), ensure_ascii=False))
        rclpy.shutdown()


def _meta(n, fast):
    return dict(script=Path(__file__).name, plan_root=str(PLAN_ROOT.relative_to(REPO)), n_tasks_requested=n, select="collision_select.json",
                settle_s=SETTLE, open_settle_s=OPEN_SETTLE, final_settle_s=FINAL_SETTLE, time_scale=TIME_SCALE, torque=TORQUE, close_pos=CLOSE_POS,
                moved_rule=f"scene_settle_check.json final：偏移 > {MOVED_D_CM} cm 或轉角 > {MOVED_ROT}°", mode="FAST" if fast else "REAL_TIME")


if __name__ == "__main__":
    main()
