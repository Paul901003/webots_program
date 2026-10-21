"""llm_label_gripper_test — 量測 Robotiq 2F-140 在不同手臂姿態下「下令張開」後的實際手指角度與指墊內側淨寬

用途（2026-10-21）：llm_label_traj_probe 記錄到下令張開（目標 0.0）後手指感測值停在 ≈0.317，需確認是否每個姿態都如此。
world：worlds/llm_label_gripper_test.wbt（= llm_label_traj_probe.wbt 只換 controller；不生成物體）。
輸入（env）：OUT_FILE（必填，已存在則不覆蓋直接結束）、POSES_JSON（選填，[[名稱, [6 關節角 deg]], ...]；預設 home 與兩個預備點）
每個姿態：手臂移到該姿態（夾爪維持張開指令）→ 等 1 s → 合起（0.7）等 3 s → 張開（0.0）等 3 s；
  合起/張開期間每個 timestep 記錄：兩指感測值、兩指墊位姿、指墊內側淨寬（左 pad 局部 z 軸上的中心距 − 厚 0.0075）。
指墊節點：從 UR5E.toolSlot 找到夾爪節點，沿 children / endPoint 逐層走訪（PROTO 節點用 getBaseNodeField、其內部一般節點用 getField；
  第一版全用 getBaseNodeField，內部節點報錯「not a PROTO node」而找不到指墊，2026-10-21 修正），取名稱含 "inner finger pad" 的 Solid。
"""
import json
import math
import os

from controller import Supervisor

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
GRIPPER_MOTORS = ["ROBOTIQ 2F-140 Gripper::left finger joint", "ROBOTIQ 2F-140 Gripper::right finger joint"]
DEFAULT_POSES = [["home", [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]],
                 ["O1_prep(long θ75)", [-10.7, -50.8, 47.6, -101.6, -87.7, -8.7]],
                 ["O2_prep(short θ90)", [-23.5, -41.7, 45.7, -93.9, -90.0, 92.5]]]
TOL_DEG, MOVE_TIMEOUT, CLOSE_POS, PAD_T = 0.5, 20.0, 0.7, 0.0075


def find_pads(sv):
    ts = sv.getFromDef("UR5E").getField("toolSlot")
    grip = None
    stack = [ts.getMFNode(i) for i in range(ts.getCount())]
    while stack and grip is None:
        n = stack.pop()
        if n.getTypeName() == "Robotiq2f140Gripper":
            grip = n; break
        f = n.getField("children")
        if f is not None:
            stack += [f.getMFNode(i) for i in range(f.getCount())]
    if grip is None:
        return None, {}
    pads, stack = {}, [grip]
    while stack:
        n = stack.pop()
        for fname in ("children", "endPoint"):
            f = n.getBaseNodeField(fname) if n.isProto() else n.getField(fname)   # PROTO 內部的一般節點用 getField
            if f is None:
                continue
            kids = [f.getMFNode(i) for i in range(f.getCount())] if fname == "children" else [f.getSFNode()]
            stack += [k for k in kids if k is not None]
        if n.getTypeName() == "Solid":
            nf = n.getBaseNodeField("name") if n.isProto() else n.getField("name")
            nm = nf.getSFString() if nf is not None else ""
            if "inner finger pad" in nm:
                pads[nm] = n
    return grip, pads


def main():
    sv = Supervisor()
    ts = int(sv.getBasicTimeStep())
    out_file = os.environ["OUT_FILE"]
    if os.path.exists(out_file):
        print("[grip] %s 已存在，不覆蓋；結束" % out_file, flush=True)
        sv.simulationSetMode(sv.SIMULATION_MODE_PAUSE)
        return
    poses = json.loads(os.environ["POSES_JSON"]) if os.environ.get("POSES_JSON") else DEFAULT_POSES
    grip_node, pads = find_pads(sv)
    print("[grip] 夾爪節點=%s 指墊=%s" % (grip_node is not None, sorted(pads)), flush=True)
    L = next((n for k, n in pads.items() if k.startswith("left")), None)
    R = next((n for k, n in pads.items() if k.startswith("right")), None)

    motors = [sv.getDevice(j) for j in JOINTS]
    sensors = [sv.getDevice(j + "_sensor") for j in JOINTS]
    grip = [sv.getDevice(g) for g in GRIPPER_MOTORS]
    gsens = [g.getPositionSensor() for g in grip]
    if any(v is None for v in motors + sensors + grip + gsens):
        raise RuntimeError("找不到手臂或夾爪裝置")
    for m in motors:
        m.setVelocity(m.getMaxVelocity() * 0.3)
    for s in sensors + gsens:
        s.enable(ts)

    def gap():
        if L is None or R is None:
            return None
        a, b = L.getPosition(), R.getPosition(); o = L.getOrientation()
        nz = [o[2], o[5], o[8]]
        return round(abs(sum((b[i] - a[i]) * nz[i] for i in range(3))) - PAD_T, 4)

    def run(sec, phase, rows):
        t = sv.getTime()
        while sv.step(ts) != -1 and sv.getTime() - t < sec:
            rows.append(dict(t=round(sv.getTime() - t, 3), phase=phase, finger=[round(s.getValue(), 4) for s in gsens],
                             gap=gap()))

    for g in grip:
        g.setPosition(0.0)
    result = []
    for name, q in poses:
        for m, v in zip(motors, q):
            m.setPosition(math.radians(v))
        t = sv.getTime()
        while sv.step(ts) != -1:
            err = max(abs(math.degrees(s.getValue()) - v) for s, v in zip(sensors, q))
            if err < TOL_DEG or sv.getTime() - t > MOVE_TIMEOUT:
                break
        rows = []
        run(1.0, "hold_open", rows)
        for g in grip:
            g.setPosition(CLOSE_POS)
        run(3.0, "close", rows)
        for g in grip:
            g.setPosition(0.0)
        run(3.0, "open", rows)
        last = {p: [r for r in rows if r["phase"] == p][-1] for p in ("hold_open", "close", "open")}
        print("[grip] %-20s arm_err=%.2f° | 移到後(張開指令) finger=%s gap=%s | 合起 finger=%s gap=%s | 再張開 finger=%s gap=%s"
              % (name, err, last["hold_open"]["finger"], last["hold_open"]["gap"], last["close"]["finger"],
                 last["close"]["gap"], last["open"]["finger"], last["open"]["gap"]), flush=True)
        result.append(dict(name=name, joint_deg=q, arm_err_deg=round(err, 2), last=last, rows=rows))
    json.dump(dict(pads_found=sorted(pads), poses=result, build_meta=dict(
        controller="controllers/llm_label_gripper_test/llm_label_gripper_test.py", world="worlds/llm_label_gripper_test.wbt",
        close_pos=CLOSE_POS, pad_thickness=PAD_T, gap_def="左 pad 局部 z 軸上兩 pad 中心距 − 0.0075")), open(out_file, "w"))
    print("[grip] 寫入 %s；完成，模擬暫停" % out_file, flush=True)
    sv.simulationSetMode(sv.SIMULATION_MODE_PAUSE)


if __name__ == "__main__":
    main()
