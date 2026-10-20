"""llm_label_traj_viewer — 在 Webots 執行 export_traj.py 匯出的完整夾取軌跡（移動、夾爪開合、直線下探/抬起），並記錄物體位置

用途（arm-ros2-capture 題目，2026-10-20，使用者要求看一段完整夾取路徑）。
world：worlds/llm_label_traj_viewer.wbt（UR5e 為 supervisor；手臂/夾爪/相機掛載同拍攝 world）。
輸入（env）：
  TRAJ_FILE  預設 data/eval/llm_label_exec_stkb3/stkb3_scene0001/O0/traj_webots.json
  SCENE      預設取 TRAJ_FILE 內 scene；物體依 data/labels/.../actual/annotations.json 的 position_m / rotation_axis_angle 生成
             （生成函式沿用 controllers/ycb_supervisor_four_view_multi 的 _make_vrml，與拍攝相同的網格/質量/碰撞體）
  OUT_FILE   預設 TRAJ_FILE 同目錄 traj_run.json（已存在則不覆蓋、直接結束）
  SPEED      手臂速度比例（預設 0.3 × 馬達最大速度，方便目視）
流程：生成物體 → 等 1 s 沉澱 → 手臂先到 home → 依序執行事件：
  move    ：6 軸 setPosition 到目標，等到誤差 < 0.5° 或逾時 MOVE_TIMEOUT
  line    ：逐個中間點 setPosition，每點等到誤差 < 0.5° 或逾時 SEG_TIMEOUT
  gripper ：open = 兩指 0.0；close = 兩指 CLOSE_POS(0.7，proto maxPosition)，等 GRIP_WAIT 秒（夾到物體時手指會停在物體表面）
每個事件結束記錄：是否到位、最大關節誤差、三個物體的世界位置；結束時印出各物體位移。模擬最後暫停。
⚠ move 是關節空間直接移動（非 MoveIt 規劃）；本軌跡未經碰撞檢查保證。
"""
import json
import math
import os
import sys

from controller import Supervisor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "controllers", "ycb_supervisor_four_view_multi"))
import ycb_supervisor_four_view_multi as YS   # noqa: E402  (_make_vrml)

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
HOME_DEG = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
GRIPPER_MOTORS = ["ROBOTIQ 2F-140 Gripper::left finger joint", "ROBOTIQ 2F-140 Gripper::right finger joint"]
TOL_DEG, MOVE_TIMEOUT, SEG_TIMEOUT, GRIP_WAIT, CLOSE_POS = 0.5, 20.0, 4.0, 2.0, 0.7


def main():
    sv = Supervisor()
    ts = int(sv.getBasicTimeStep())
    traj_file = os.environ.get("TRAJ_FILE", os.path.join(
        REPO, "data/eval/llm_label_exec_stkb3/stkb3_scene0001/O0/traj_webots.json"))
    out_file = os.environ.get("OUT_FILE", os.path.join(os.path.dirname(traj_file), "traj_run.json"))
    speed = float(os.environ.get("SPEED", "0.3"))
    if os.path.exists(out_file):
        print("[traj] %s 已存在，不覆蓋；結束（要重跑請設 OUT_FILE 為新檔名）" % out_file, flush=True)
        sv.simulationSetMode(sv.SIMULATION_MODE_PAUSE)
        return
    traj = json.load(open(traj_file))
    scene = os.environ.get("SCENE", traj["scene"])
    sys.path.insert(0, os.path.join(REPO, "srp", "io"))
    from labels import label_dir
    ann = json.load(open(os.path.join(str(label_dir(scene)), "actual", "annotations.json")))
    objs = ann["images"][0]["objects"]

    root = sv.getRoot().getField("children")
    nodes = {}
    for o in objs:
        x, y, z = o["position_m"]
        root.importMFNodeFromString(-1, YS._make_vrml(o["name"], x, y, z))
        n = root.getMFNode(-1)
        ra = o.get("rotation_axis_angle", [0, 1, 0, 0])
        n.getField("rotation").setSFRotation([float(v) for v in ra])
        nodes[o["name"]] = n
    motors = [sv.getDevice(j) for j in JOINTS]
    sensors = [sv.getDevice(j + "_sensor") for j in JOINTS]
    grip = [sv.getDevice(g) for g in GRIPPER_MOTORS]
    if any(v is None for v in motors + sensors + grip):
        raise RuntimeError("找不到手臂或夾爪裝置")
    for m in motors:
        m.setVelocity(m.getMaxVelocity() * speed)
    for s in sensors:
        s.enable(ts)

    def wait(sec):
        t = sv.getTime()
        while sv.step(ts) != -1 and sv.getTime() - t < sec:
            pass

    def go(q, timeout):
        for m, v in zip(motors, q):
            m.setPosition(math.radians(v))
        t = sv.getTime()
        err = 999.0
        while sv.step(ts) != -1:
            err = max(abs(math.degrees(s.getValue()) - v) for s, v in zip(sensors, q))
            if err < TOL_DEG or sv.getTime() - t > timeout:
                break
        return err

    def obj_pos():
        return {k: [round(v, 4) for v in n.getPosition()] for k, n in nodes.items()}

    for g in grip:
        g.setPosition(0.0)
    wait(1.0)
    p0 = obj_pos()
    err = go(HOME_DEG, MOVE_TIMEOUT)
    print("[traj] home err=%.2f° 物體初始 %s" % (err, p0), flush=True)
    log = []
    for i, ev in enumerate(traj["events"]):
        if ev["type"] == "move":
            err = go(ev["q"], MOVE_TIMEOUT); ok = err < TOL_DEG
        elif ev["type"] == "line":
            errs = [go(q, SEG_TIMEOUT) for q in ev["qs"]]
            err = max(errs); ok = err < TOL_DEG
        else:
            for g in grip:
                g.setPosition(0.0 if ev["state"] == "open" else CLOSE_POS)
            wait(GRIP_WAIT)
            err, ok = 0.0, True
        rec = dict(i=i, label=ev["label"], type=ev["type"], ok=ok, max_err_deg=round(err, 2),
                   finger_pos=[round(g.getTargetPosition(), 3) for g in grip], objects=obj_pos())
        log.append(rec)
        print("[traj] %2d %-22s ok=%s err=%.2f° 物體=%s" % (i, ev["label"], ok, err, rec["objects"]), flush=True)
    p1 = obj_pos()
    disp = {k: [round(b - a, 4) for a, b in zip(p0[k], p1[k])] for k in p0}
    print("[traj] 物體位移(終-初) %s" % disp, flush=True)
    json.dump(dict(traj_file=traj_file, scene=scene, objects_initial=p0, objects_final=p1, displacement=disp, events=log,
                   build_meta=dict(controller="controllers/llm_label_traj_viewer/llm_label_traj_viewer.py",
                                   world="worlds/llm_label_traj_viewer.wbt", speed=speed, tol_deg=TOL_DEG,
                                   move_timeout_s=MOVE_TIMEOUT, seg_timeout_s=SEG_TIMEOUT, grip_wait_s=GRIP_WAIT,
                                   close_pos=CLOSE_POS)),
              open(out_file, "w"), indent=1, ensure_ascii=False)
    print("[traj] 寫入 %s；完成，模擬暫停" % out_file, flush=True)
    sv.simulationSetMode(sv.SIMULATION_MODE_PAUSE)


if __name__ == "__main__":
    main()
