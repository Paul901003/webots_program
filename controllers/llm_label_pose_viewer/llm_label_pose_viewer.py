"""llm_label_pose_viewer — 在 Webots 依序擺出指定的手臂關節姿態，停留供目視，並記錄實際接觸點與夾爪根節點位姿

用途（arm-ros2-capture 題目，2026-10-20）：檢驗「MoveIt 判定碰撞的姿態，在 Webots 是否也碰撞」以及夾爪掛載是否一致。
world：worlds/llm_label_pose_viewer.wbt（UR5e 為 supervisor，selfCollision TRUE；手臂/夾爪/相機掛載同拍攝 world）。
輸入（env）：
  POSE_FILE  stage1b.json 路徑（預設 data/eval/llm_label_exec_stkb3/stkb3_scene0001/O0/stage1b.json）
             取每個高階步的 prep_ik.joint_deg 與 descend_line.q_end；最前面加 home [0,-90,90,-90,-90,0]
             （同 ycb_supervisor_four_view_multi.HOME_POSE_DEG）。
             2026-10-21 加：若檔案含 "poses"（[{name, joint_deg, ...}]，如 diag_export_rejected_poses.py 輸出），
             則改讀此清單（最前面同樣加 home），其餘欄位原樣附到輸出紀錄。
  OUT_FILE   輸出 JSON（預設 POSE_FILE 同目錄 webots_pose_check.json；已存在則不覆蓋、直接結束並印出）
  HOLD_SEC   每個姿態停留秒數（預設 5）
  SHOT_DIR   若設定：每個姿態停留結束時以 Supervisor.exportImage 存 3D 視窗截圖 <序號>_<姿態>.png
             （2026-10-20 加：本 session 連不到桌面顯示器，改以 xvfb-run 執行、事後看圖）
流程：每個姿態用手臂馬達 setPosition（最大速度）移過去 → 等到 6 軸誤差全 < 0.5° 或逾時 MOVE_TIMEOUT 秒 →
  停留 HOLD_SEC → 記錄：實際關節角（sensor）、最大關節誤差、夾爪根節點（DEF GRIPPER）世界位置/旋轉矩陣、
  機器人自身及其子孫的接觸點（getContactPoints(True)；每點的 node 名稱以 getField("name") 取，取不到記 type 名）。
  夾爪維持全開（finger joint 0）。移動是實體驅動（不是瞬移）→ 途中若被碰撞擋住，會表現為逾時與大誤差。
"""
import json
import math
import os
import sys

from controller import Supervisor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
HOME_DEG = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
MOVE_TIMEOUT = 15.0
TOL_DEG = 0.5
GRIPPER_MOTORS = ["ROBOTIQ 2F-140 Gripper::left finger joint", "ROBOTIQ 2F-140 Gripper::right finger joint"]


def node_label(sv, nid):
    n = sv.getFromId(nid)
    if n is None:
        return "id%d" % nid
    try:
        f = n.getField("name")
        if f is not None:
            return f.getSFString()
    except Exception:
        pass
    return n.getTypeName()


def main():
    sv = Supervisor()
    ts = int(sv.getBasicTimeStep())
    pose_file = os.environ.get("POSE_FILE", os.path.join(
        REPO, "data/eval/llm_label_exec_stkb3/stkb3_scene0001/O0/stage1b.json"))
    out_file = os.environ.get("OUT_FILE", os.path.join(os.path.dirname(pose_file), "webots_pose_check.json"))
    hold = float(os.environ.get("HOLD_SEC", "5"))
    shot_dir = os.environ.get("SHOT_DIR")
    if shot_dir:
        os.makedirs(shot_dir, exist_ok=True)
    if os.path.exists(out_file):
        print("[viewer] %s 已存在，不覆蓋；結束" % out_file, flush=True)
        sv.simulationSetMode(sv.SIMULATION_MODE_PAUSE)
        return

    d = json.load(open(pose_file))
    poses = [("home", HOME_DEG)]
    extra = {}
    for p_ in d.get("poses", []):
        poses.append((p_["name"], p_["joint_deg"]))
        extra[p_["name"]] = {k: v for k, v in p_.items() if k not in ("name", "joint_deg")}
    for st in d.get("steps", []):
        tag = "%s(%s)" % (st["action"]["action"], st["action"]["target"])
        if st.get("prep_ik", {}).get("joint_deg"):
            poses.append((tag + " prep", st["prep_ik"]["joint_deg"]))
        if st.get("descend_line", {}).get("q_end"):
            poses.append((tag + " descend_end", st["descend_line"]["q_end"]))

    motors = [sv.getDevice(j) for j in JOINTS]
    sensors = [sv.getDevice(j + "_sensor") for j in JOINTS]
    if any(m is None for m in motors) or any(s is None for s in sensors):
        raise RuntimeError("找不到手臂馬達/感測器")
    for m in motors:
        m.setVelocity(m.getMaxVelocity())
    for s in sensors:
        s.enable(ts)
    for gname in GRIPPER_MOTORS:
        g = sv.getDevice(gname)
        if g is None:
            raise RuntimeError("找不到夾爪馬達 %s" % gname)
        g.setPosition(0.0)
    me = sv.getSelf()
    grip = sv.getFromDef("UR5E.GRIPPER")
    print("[viewer] poses=%d gripper_node=%s" % (len(poses), grip is not None), flush=True)

    results = []
    for name, q in poses:
        for m, v in zip(motors, q):
            m.setPosition(math.radians(v))
        t0 = sv.getTime()
        while sv.step(ts) != -1:
            err = max(abs(math.degrees(s.getValue()) - v) for s, v in zip(sensors, q))
            if err < TOL_DEG or sv.getTime() - t0 > MOVE_TIMEOUT:
                break
        move_t = sv.getTime() - t0
        t1 = sv.getTime()
        while sv.step(ts) != -1 and sv.getTime() - t1 < hold:
            pass
        actual = [math.degrees(s.getValue()) for s in sensors]
        err = max(abs(a - v) for a, v in zip(actual, q))
        cps = me.getContactPoints(True)
        contacts = {}
        for cp in cps:
            lab = node_label(sv, cp.node_id)
            contacts[lab] = contacts.get(lab, 0) + 1
        rec = dict(pose=name, cmd_deg=q, actual_deg=actual, max_err_deg=err, reached=err < TOL_DEG,
                   move_time_s=round(move_t, 2), n_contact_points=len(cps), contact_nodes=contacts)
        rec.update(extra.get(name, {}))
        if grip is not None:
            rec["gripper_pos"] = list(grip.getPosition())
            rec["gripper_R_rowmajor"] = list(grip.getOrientation())
        if shot_dir:
            fn = os.path.join(shot_dir, "%02d_%s.png" % (len(results), name.replace(" ", "_").replace("(", "").replace(")", "")))
            sv.exportImage(fn, 90)
            for _ in range(3):
                sv.step(ts)
            rec["screenshot"] = fn
        results.append(rec)
        print("[viewer] %-26s reached=%s max_err=%.2f° move=%.1fs contacts=%d %s" % (
            name, rec["reached"], err, move_t, len(cps), contacts), flush=True)

    json.dump(dict(pose_file=pose_file, poses=results,
                   build_meta=dict(controller="controllers/llm_label_pose_viewer/llm_label_pose_viewer.py",
                                   world="worlds/llm_label_pose_viewer.wbt", hold_sec=hold,
                                   move_timeout_s=MOVE_TIMEOUT, tol_deg=TOL_DEG, gripper="open (0)",
                                   motion="motor setPosition at max velocity (physical, not teleport)")),
              open(out_file, "w"), indent=1, ensure_ascii=False)
    print("[viewer] 寫入 %s；完成，模擬暫停" % out_file, flush=True)
    sv.simulationSetMode(sv.SIMULATION_MODE_PAUSE)


if __name__ == "__main__":
    main()
