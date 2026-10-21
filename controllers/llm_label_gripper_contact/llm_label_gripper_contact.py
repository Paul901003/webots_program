"""llm_label_gripper_contact — 找出 selfCollision TRUE 時夾爪張開停在 ≈0.317 rad 是哪些零件的碰撞外形互相接觸

用途（2026-10-21）：llm_label_gripper_test 量到 selfCollision TRUE → 張開停 0.317 rad（淨寬 0.0749），FALSE → 0 rad（0.1285）。
world：worlds/llm_label_gripper_contact.wbt（= llm_label_gripper_test.wbt 只換 controller；selfCollision TRUE；無物體）。
流程：手臂在 home；從 UR5E.toolSlot 走訪夾爪全部 Solid（PROTO 節點用 getBaseNodeField、內部一般節點用 getField），
  對每個 Solid 呼叫 enableContactPointsTracking（R2025a 需先啟用才會回報接觸點）；合起（0.7）3 s → 張開（0.0）3 s；
  張開最後一個 timestep 讀每個 Solid 的 getContactPoints()，以接觸點座標（相距 < 1 mm）配對兩個 Solid。
v2（2026-10-21）：v1 對每個內部 Solid 個別啟用追蹤，結果 0 個接觸點（內部節點 getId() = -1，個別追蹤無效）。
  v2 改為對夾爪根節點與 UR5E 根節點以 includeDescendants=True 啟用並讀取；接觸點以座標對照各夾爪 Solid 位置（最近者）標註，
  並列出 node_id。v1 輸出檔 gripper_contact_test.json 保留（pairs=0，無效）。
輸入（env）：OUT_FILE（必填，已存在則不覆蓋直接結束）
輸出：{solids:[name], finger_end:[2], contacts_by_solid:{name:[[x,y,z,node_id]...]}, pairs:[[nameA,nameB,[x,y,z]]...]}
"""
import json
import math
import os

from controller import Supervisor

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
GRIPPER_MOTORS = ["ROBOTIQ 2F-140 Gripper::left finger joint", "ROBOTIQ 2F-140 Gripper::right finger joint"]
HOME_DEG = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
CLOSE_POS = 0.7


def fld(n, name):
    return n.getBaseNodeField(name) if n.isProto() else n.getField(name)


def gripper_solids(sv):
    ts = sv.getFromDef("UR5E").getField("toolSlot")
    stack, grip = [ts.getMFNode(i) for i in range(ts.getCount())], None
    while stack:
        n = stack.pop()
        if n.getTypeName() == "Robotiq2f140Gripper":
            grip = n; break
        f = n.getField("children")
        if f is not None:
            stack += [f.getMFNode(i) for i in range(f.getCount())]
    if grip is None:
        raise RuntimeError("找不到夾爪節點")
    out, stack = {}, [grip]
    while stack:
        n = stack.pop()
        for fname in ("children", "endPoint"):
            f = fld(n, fname)
            if f is None:
                continue
            kids = [f.getMFNode(i) for i in range(f.getCount())] if fname == "children" else [f.getSFNode()]
            stack += [k for k in kids if k is not None]
        if n.getTypeName() in ("Solid", "Robotiq2f140Gripper"):
            nf = fld(n, "name")
            nm = nf.getSFString() if nf is not None else "?"
            out["%s#%d" % (nm, n.getId())] = n
    return out


def main():
    sv = Supervisor()
    ts = int(sv.getBasicTimeStep())
    out_file = os.environ["OUT_FILE"]
    if os.path.exists(out_file):
        print("[contact] %s 已存在，不覆蓋；結束" % out_file, flush=True)
        sv.simulationSetMode(sv.SIMULATION_MODE_PAUSE)
        return
    solids = gripper_solids(sv)
    print("[contact] 夾爪 Solid %d 個：%s" % (len(solids), sorted(solids)), flush=True)
    roots = {"gripper": next(n for k, n in solids.items() if k.startswith("ROBOTIQ 2F-140 Gripper#")),
             "ur5e": sv.getFromDef("UR5E")}
    for n in roots.values():
        n.enableContactPointsTracking(ts, True)
    motors = [sv.getDevice(j) for j in JOINTS]
    sensors = [sv.getDevice(j + "_sensor") for j in JOINTS]
    grip = [sv.getDevice(g) for g in GRIPPER_MOTORS]
    gsens = [g.getPositionSensor() for g in grip]
    for s in sensors + gsens:
        s.enable(ts)
    for m, v in zip(motors, HOME_DEG):
        m.setVelocity(m.getMaxVelocity() * 0.3); m.setPosition(math.radians(v))

    def run(sec):
        t = sv.getTime()
        while sv.step(ts) != -1 and sv.getTime() - t < sec:
            pass

    run(3.0)
    for g in grip:
        g.setPosition(CLOSE_POS)
    run(3.0)
    for g in grip:
        g.setPosition(0.0)
    run(3.0)
    fin = [round(s.getValue(), 4) for s in gsens]
    pos = {k: list(n.getPosition()) for k, n in solids.items()}
    by = {}
    for rk, n in roots.items():
        pts = []
        for cp in n.getContactPoints(True):
            p = [round(c, 5) for c in cp.point]
            near = sorted(pos, key=lambda k: math.dist(p, pos[k]))[:3]
            pts.append(p + [cp.node_id] + [[k, round(math.dist(p, pos[k]), 4)] for k in near])
        by[rk] = pts
    pairs = []
    names = sorted(by)
    print("[contact] 張開結束 finger=%s" % fin, flush=True)
    for k in names:
        print("[contact] %s（含子孫）接觸點 %d 個" % (k, len(by[k])), flush=True)
        for p in by[k][:30]:
            print("[contact]   at %s node_id=%s 最近零件=%s" % (p[:3], p[3], p[4:]), flush=True)
    json.dump(dict(solids=sorted(solids), solid_pos=pos, finger_end=fin, contacts_by_root=by, version="v2", build_meta=dict(
        controller="controllers/llm_label_gripper_contact/llm_label_gripper_contact.py",
        world="worlds/llm_label_gripper_contact.wbt", pose="home", note="張開 3 s 後最後一個 timestep 的接觸點")),
        open(out_file, "w"), ensure_ascii=False)
    print("[contact] 寫入 %s；完成，模擬暫停" % out_file, flush=True)
    sv.simulationSetMode(sv.SIMULATION_MODE_PAUSE)


if __name__ == "__main__":
    main()
