#!/usr/bin/python3
"""phys_formal_sync.py — 正式題目 v3 的 G-G 物理模擬（TASK_SPEC §15；使用者 2026-11-19「好」）。★ 新檔；sayplan_nl_20261111/ 的舊檔不動。
＝sayplan_nl_20261111/plan_exec_phys_sync.py（同步步進）＋plan_exec_phys.py 的每題流程與參數（逐行沿用 main 的迴圈），只改讀檔：
  1. 題目：data/eval/llm_label_tasks_formal_k20_v3/tasks.json 中規劃 correct 的題（494）；規劃結果 539 題在 llm_label_plan_formal_gg_v2、
     1 題在 llm_label_plan_formal_gg_v3（同 summarize_gg_v3.py 的對應與斷言）。軌跡＝最後一輪 check_o.trajectory。
  2. annotations：data/labels/<組>/<N>/<scene>/actual/annotations.json；場景圖：nb/occb → llm_label_sg_formal_world、stkb → llm_label_sg_stkb_world
     （同規劃檢查器；節點名須與 annotations 物體相同）。
  3. moved_settle 記 None（新場景沒有 scene_settle_check；TASK_SPEC §15 定案不補做）。
  4. 列以 key 識別（另記 scene、cell、group、type）；--keys 只跑指定 key 前綴。
不變：同步步進（TS 0.016、WALL_S 0.03）、碰撞體 collision_select.json（其餘原碰撞體；071_nine_hole_peg_test 原碰撞方塊 xy 比實物大約 1.6 倍，
  與資料集拍攝及舊物理模擬相同，使用者 2026-11-19 同意不改）、SETTLE 1.5、OPEN_SETTLE 1.0、FINAL_SETTLE 1.5、TIME_SCALE 3、力矩 0.85、
  --lift-check（pick 後被夾物抬升 ≥ 0.05 m）、--fast、接觸追蹤（track_start／track_get）。成功判定在 phys_formal_report.py。
前置：llm_label/ros2/grasp_webots_launch.py 已啟動（由 phys_formal_rep5.py 每輪新開、跑完關）。
輸出：phys_formal_runs/<--out>（已存在 raise，除非 --resume）。
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OLD = REPO / "llm_label" / "experiments" / "sayplan_nl_20261111"
sys.path.insert(0, str(OLD))
import plan_exec_phys_sync as PS   # noqa: E402  (import 即替換 grasp_phys_ros2 的 run／wait／detect_grip 與 Sup 為同步版)
import plan_exec_phys as PE        # noqa: E402
import grasp_phys_ros2 as GP       # noqa: E402

import rclpy                        # noqa: E402
from std_msgs.msg import Float64    # noqa: E402

EVAL = REPO / "data" / "eval"
TASKS = EVAL / "llm_label_tasks_formal_k20_v3" / "tasks.json"
ROOTS = {"llm_label_plan_formal_gg_v2": "data/eval/llm_label_tasks_formal_k20_v2/tasks.json",
         "llm_label_plan_formal_gg_v3": "data/eval/llm_label_tasks_formal_k20_v3/tasks.json"}
SG_ROOT = {"nb": "llm_label_sg_formal_world", "occb": "llm_label_sg_formal_world", "stkb": "llm_label_sg_stkb_world"}
RUNS = HERE / "phys_formal_runs"
N_CORRECT = 494


def load_tasks():
    out = []
    for t in json.loads(TASKS.read_text())["tasks"]:
        hits = [r for r in ROOTS if (EVAL / r / t["scene"] / f"{t['key'][:16]}.json").exists()]
        if len(hits) != 1:
            raise RuntimeError(f"{t['scene']} {t['key'][:16]}：規劃結果檔 {len(hits)} 個")
        d = json.loads((EVAL / hits[0] / t["scene"] / f"{t['key'][:16]}.json").read_text())
        if d["build_meta"]["tasks_file"] != ROOTS[hits[0]] or d["task"]["key"] != t["key"]:
            raise RuntimeError(f"{t['scene']}：規劃結果來源不符")
        if d["task"]["correct"]:
            out.append((t, d["task"], hits[0]))
    if len(out) != N_CORRECT:
        raise RuntimeError(f"規劃正確題數 {len(out)} != {N_CORRECT}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys"); ap.add_argument("--out", required=True); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--lift-check", action="store_true"); ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    sel = json.loads((OLD / "collision_select.json").read_text())["collision"]
    T = load_tasks()
    if a.keys:
        ks = a.keys.split(","); hit = {k: [x for x in T if x[0]["key"].startswith(k)] for k in ks}
        if any(len(v) != 1 for v in hit.values()):
            raise ValueError(f"--keys 對到的題數不是 1：{ {k: len(v) for k, v in hit.items()} }")
        T = [v[0] for v in hit.values()]
    RUNS.mkdir(exist_ok=True); out_p = RUNS / a.out
    if out_p.exists() and not a.resume:
        raise RuntimeError(f"{out_p} 已存在")
    rows = json.loads(out_p.read_text())["rows"] if a.resume and out_p.exists() else []
    done = {r["key"] for r in rows}
    meta = lambda: dict(script="llm_label/experiments/task_design_20261115/phys_formal_sync.py", base_scripts=["plan_exec_phys_sync.py", "plan_exec_phys.py"],
                        tasks_file=str(TASKS.relative_to(REPO)), plan_roots=list(ROOTS), n_tasks_requested=len(T), select="sayplan_nl_20261111/collision_select.json",
                        settle_s=PE.SETTLE, open_settle_s=PE.OPEN_SETTLE, final_settle_s=PE.FINAL_SETTLE, time_scale=PE.TIME_SCALE, torque=GP.TORQUE,
                        close_pos=GP.CLOSE_POS, sync=True, step_s=PS.TS, wall_wait_s=PS.WALL_S, lift_check=a.lift_check, lift_ok_m=GP.LIFT_OK,
                        mode="FAST" if a.fast else "REAL_TIME", moved_settle="None（新場景無 scene_settle_check）",
                        note="071_nine_hole_peg_test 用原碰撞方塊（xy 約實物 1.6 倍；同資料集拍攝與舊物理模擬）")
    rclpy.init(); nd = GP.N(); sup = PS.SyncSup()
    tq = nd.create_publisher(Float64, "/ur5e/gripper_torque_limit", 10)
    for ac in (nd.arm, nd.grip):
        if not ac.wait_for_server(timeout_sec=30):
            sys.exit("找不到 follow_joint_trajectory action")
    tq.publish(Float64(data=GP.TORQUE)); nd.wait(0.3)
    sup.cmd(cmd="mode", fast=a.fast)

    def poses():
        return {o["name"]: dict(pos=[round(v, 5) for v in o["pos"]], rot=[round(v, 6) for v in o["rot"]]) for o in sup.cmd(cmd="scene_poses")["objects"]}

    def home():
        sup.cmd(cmd="remove_scene")
        nd.run(nd.grip, GP.G, [[0.0, 0.0]], [1.0]); nd.run(nd.arm, GP.J, [[math.radians(v) for v in GP.HOME]], [5.0]); nd.wait(0.5)
        js = dict(zip(nd.js.name, nd.js.position)); q = [math.degrees(js[j]) for j in GP.J]
        if max(abs(x - y) for x, y in zip(q, GP.HOME)) > 0.5:
            raise RuntimeError(f"手臂未到 HOME：{q}")
        return q

    try:
        for k, (t, rec, root) in enumerate(T):
            if t["key"] in done:
                continue
            T0 = time.time(); q_home = home(); sc, g = t["scene"], t["group"]
            n_ = sc.split("_")[0][len(g):]
            ann = json.loads((REPO / "data" / "labels" / g / n_ / sc / "actual" / "annotations.json").read_text())["images"][0]["objects"]
            sg = json.loads((EVAL / SG_ROOT[g] / sc / "scene_graph.json").read_text())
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
            sup.cmd(cmd="spawn_scene", objects=objs); sup.cmd(cmd="wait", sec=PE.SETTLE); p_init = poses()
            sup.cmd(cmd="track_start")
            traj = rec["rounds"][-1]["check_o"]["trajectory"]
            A, B = names[t["a"]], names[t["b"]]
            if (A, B) != (t["name_a"], t["name_b"]):
                raise RuntimeError(f"{sc}：A/B 名稱與題目不符")
            picked = [names[int(s["action"].split("(O")[1].split(")")[0])] for s in traj if s["action"].startswith("pick")]
            steps, stop = [], None
            for s in traj:
                st = dict(step=s["step"], action=s["action"], seg_err=[], grip=None, contacts=None)
                p_before = poses() if (a.lift_check and s["action"].startswith("pick")) else None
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
                        if grip != "object" and not a.lift_check:
                            stop = f"grip_{grip}"; break
                    elif gseg["kind"] == "gripper":
                        nd.run(nd.grip, GP.G, [[0.0, 0.0]], [1.0]); sup.cmd(cmd="wait", sec=PE.OPEN_SETTLE)
                    else:
                        raise RuntimeError(f"未知段落 {gseg['kind']}")
                st.update(poses=poses(), fingers=nd.fingers()); steps.append(st)
                if p_before is not None and not stop:
                    x = names[int(s["action"].split("(O")[1].split(")")[0])]
                    st["lift_dz"] = round(st["poses"][x]["pos"][2] - p_before[x]["pos"][2], 4)
                    if st["lift_dz"] < GP.LIFT_OK:
                        stop = "lift_fail"
                if stop:
                    break
            sup.cmd(cmd="wait", sec=PE.FINAL_SETTLE); p_final = poses(); trk = sup.cmd(cmd="track_get")
            rows.append(dict(key=t["key"], scene=sc, group=g, cell=t["cell"], rank=t["rank"], type=t["type"], instruction=t["instruction"],
                             plan_root=root, a=t["a"], b=t["b"], A=A, B=B, plan=[s["action"] for s in traj], n_steps=len(traj), picked=picked,
                             stop=stop, completed=stop is None, moved_settle=None,
                             collision={o["name"]: ("orig" if o["name"] not in sel else sel[o["name"]]["kind"]) for o in ann},
                             ann={o["name"]: dict(pos=o["position_m"], aa=o["rotation_axis_angle"]) for o in ann},
                             init=p_init, steps=steps, final=p_final, contacts_last=trk["last"], t_end_sim=trk["t"],
                             home_deg=[round(v, 3) for v in q_home], t=round(time.time() - T0, 1)))
            r = rows[-1]
            print(f"[{k + 1}/{len(T)}] {r['cell']}#{r['rank']} {sc} {len(traj)}步 完成={r['completed']} stop={stop} "
                  f"夾取判定 {[x['grip'] for x in steps if x['grip']]} ({r['t']}s)", flush=True)
            out_p.write_text(json.dumps(dict(build_meta=meta(), rows=rows), ensure_ascii=False))
        home()
    finally:
        out_p.write_text(json.dumps(dict(build_meta=dict(meta(), complete=len(rows) == len(T)), rows=rows), ensure_ascii=False))
        rclpy.shutdown()


if __name__ == "__main__":
    main()
