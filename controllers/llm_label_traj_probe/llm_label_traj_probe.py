"""llm_label_traj_probe — 執行同一份夾取軌跡（格式同 llm_label_traj_viewer），並在每個模擬步記錄夾爪各零件與物體的位姿

用途（2026-10-21）：Webots 中糖盒（O1）在直線下探時被推倒，需量測：夾爪張開時兩指墊內側實際淨寬、物體從哪一步開始移動、
  當時夾爪哪個零件離物體最近。不判斷原因，只記錄數據。
world：worlds/llm_label_traj_probe.wbt（= llm_label_traj_viewer.wbt 只換 controller 名稱）。
輸入（env）：TRAJ_FILE（必填）、OUT_FILE（必填，已存在則不覆蓋直接結束）、SPEED（預設 0.3）、EVERY（每幾個 timestep 記一筆，預設 1）
夾爪零件：從 UR5E.toolSlot 沿節點樹走訪夾爪，取名稱含 pad/finger/knuckle 的 Solid（印出找到的名稱；找不到指墊則 raise）。
  （2026-10-21 前用 getFromId 掃描，找不到 PROTO 內部節點，舊輸出 parts_found 皆空、open_gap 為 null。）
記錄（OUT_FILE JSON）：
  parts_found：零件名稱清單
  open_gap：夾爪張開、移到預備點後，左右 inner finger pad 中心沿 pad 法向（pad 局部 z 軸）距離減 pad 厚 0.0075 的值
  samples：[{t, event, seg, joints_deg, finger_sensors, parts:{name:[x,y,z, R(9)]}, objects:{name:[x,y,z, R(9)]}}]
  （只在 line 與 gripper 事件期間記錄；move 事件只記結束時一筆）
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
PAD_T = 0.0075
KEYS = ("pad", "finger", "knuckle")


def main():
    sv = Supervisor()
    ts = int(sv.getBasicTimeStep())
    traj_file, out_file = os.environ["TRAJ_FILE"], os.environ["OUT_FILE"]
    speed = float(os.environ.get("SPEED", "0.3"))
    every = int(os.environ.get("EVERY", "1"))
    if os.path.exists(out_file):
        print("[probe] %s 已存在，不覆蓋；結束" % out_file, flush=True)
        sv.simulationSetMode(sv.SIMULATION_MODE_PAUSE)
        return
    traj = json.load(open(traj_file))
    scene = traj["scene"]
    sys.path.insert(0, os.path.join(REPO, "srp", "io"))
    from labels import label_dir
    objs = json.load(open(os.path.join(str(label_dir(scene)), "actual", "annotations.json")))["images"][0]["objects"]

    root = sv.getRoot().getField("children")
    nodes = {}
    for o in objs:
        x, y, z = o["position_m"]
        root.importMFNodeFromString(-1, YS._make_vrml(o["name"], x, y, z))
        n = root.getMFNode(-1)
        n.getField("rotation").setSFRotation([float(v) for v in o.get("rotation_axis_angle", [0, 1, 0, 0])])
        nodes[o["name"]] = n

    # 2026-10-21 修正：原以 getFromId(1..20000) 掃描，找不到夾爪 PROTO 內部 Solid（舊輸出 parts_found 皆為空）；
    # 改同 llm_label_gripper_test.find_pads：從 UR5E.toolSlot 找夾爪節點，沿 children / endPoint 逐層走訪
    # （PROTO 節點用 getBaseNodeField、其內部一般節點用 getField）。
    def fld(n, name):
        return n.getBaseNodeField(name) if n.isProto() else n.getField(name)

    ts_f = sv.getFromDef("UR5E").getField("toolSlot")
    stack, grip_node = [ts_f.getMFNode(i) for i in range(ts_f.getCount())], None
    while stack:
        n = stack.pop()
        if n.getTypeName().startswith("Robotiq2f140Gripper"):
            grip_node = n; break
        f = n.getField("children")
        if f is not None:
            stack += [f.getMFNode(i) for i in range(f.getCount())]
    if grip_node is None:
        raise RuntimeError("找不到夾爪節點")
    parts, stack = {}, [grip_node]
    while stack:
        n = stack.pop()
        for fname in ("children", "endPoint"):
            f = fld(n, fname)
            if f is None:
                continue
            kids = [f.getMFNode(i) for i in range(f.getCount())] if fname == "children" else [f.getSFNode()]
            stack += [k for k in kids if k is not None]
        if n.getTypeName() == "Solid":
            nf = fld(n, "name")
            nm = nf.getSFString() if nf is not None else ""
            if any(k in nm for k in KEYS):
                parts[nm if nm not in parts else "%s#%d" % (nm, len(parts))] = n
    if not any("inner finger pad" in k for k in parts):
        raise RuntimeError("找不到指墊：%s" % sorted(parts))
    print("[probe] 夾爪零件 %d 個：%s" % (len(parts), sorted(parts)), flush=True)

    motors = [sv.getDevice(j) for j in JOINTS]
    sensors = [sv.getDevice(j + "_sensor") for j in JOINTS]
    grip = [sv.getDevice(g) for g in GRIPPER_MOTORS]
    gsens = [g.getPositionSensor() for g in grip]
    if any(v is None for v in motors + sensors + grip + gsens):
        raise RuntimeError("找不到手臂或夾爪裝置")
    for m in motors:
        m.setVelocity(m.getMaxVelocity() * speed)
    for s in sensors + gsens:
        s.enable(ts)

    def pose(n):
        return [round(v, 5) for v in list(n.getPosition()) + list(n.getOrientation())]

    samples, state = [], dict(event="init", seg=-1, k=0)

    def record(force=False):
        state["k"] += 1
        if not force and state["k"] % every:
            return
        samples.append(dict(t=round(sv.getTime(), 3), event=state["event"], seg=state["seg"],
                            joints_deg=[round(math.degrees(s.getValue()), 3) for s in sensors],
                            finger_sensors=[round(s.getValue(), 4) for s in gsens],
                            parts={k: pose(n) for k, n in parts.items()},
                            objects={k: pose(n) for k, n in nodes.items()}))

    def step(rec):
        r = sv.step(ts)
        if rec and r != -1:
            record()
        return r

    def wait(sec, rec):
        t = sv.getTime()
        while step(rec) != -1 and sv.getTime() - t < sec:
            pass

    def go(q, timeout, rec):
        for m, v in zip(motors, q):
            m.setPosition(math.radians(v))
        t, err = sv.getTime(), 999.0
        while step(rec) != -1:
            err = max(abs(math.degrees(s.getValue()) - v) for s, v in zip(sensors, q))
            if err < TOL_DEG or sv.getTime() - t > timeout:
                break
        return err

    def gap():
        L = [k for k in parts if "left inner finger pad" in k]; R = [k for k in parts if "right inner finger pad" in k]
        if len(L) != 1 or len(R) != 1:
            return None
        a, b = pose(parts[L[0]]), pose(parts[R[0]])
        nz = [a[3 + 2], a[3 + 5], a[3 + 8]]                       # 左 pad 局部 z 軸（R 第三欄）
        d = abs(sum((b[i] - a[i]) * nz[i] for i in range(3)))
        return round(d - PAD_T, 4)

    for g in grip:
        g.setPosition(0.0)
    wait(1.0, False)
    err = go(HOME_DEG, MOVE_TIMEOUT, False)
    print("[probe] home err=%.2f°" % err, flush=True)
    open_gap, log = None, []
    for i, ev in enumerate(traj["events"]):
        state["event"], state["seg"] = ev["label"], -1
        if ev["type"] == "move":
            err = go(ev["q"], MOVE_TIMEOUT, False); record(force=True)
        elif ev["type"] == "line":
            errs = []
            for j, q in enumerate(ev["qs"]):
                state["seg"] = j
                errs.append(go(q, SEG_TIMEOUT, True))
            err = max(errs)
        else:
            for g in grip:
                g.setPosition(0.0 if ev["state"] == "open" else CLOSE_POS)
            wait(GRIP_WAIT, True); err = 0.0
            if ev["state"] == "open" and open_gap is None:
                open_gap = gap()
                print("[probe] 張開時指墊內側淨寬 = %s m" % open_gap, flush=True)
        log.append(dict(i=i, label=ev["label"], max_err_deg=round(err, 2)))
        print("[probe] %2d %s err=%.2f° 物體=%s" % (i, ev["label"], err,
                                                   {k: [round(v, 3) for v in n.getPosition()] for k, n in nodes.items()}), flush=True)
    json.dump(dict(traj_file=traj_file, scene=scene, parts_found=sorted(parts), open_gap=open_gap, events=log,
                   samples=samples, build_meta=dict(controller="controllers/llm_label_traj_probe/llm_label_traj_probe.py",
                                                    world=os.path.relpath(sv.getWorldPath(), REPO), speed=speed, every=every,
                                                    pad_thickness=PAD_T, close_pos=CLOSE_POS)),
              open(out_file, "w"))
    print("[probe] 寫入 %s（%d 筆）；完成，模擬暫停" % (out_file, len(samples)), flush=True)
    sv.simulationSetMode(sv.SIMULATION_MODE_PAUSE)


if __name__ == "__main__":
    main()
