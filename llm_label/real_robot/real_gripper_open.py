#!/usr/bin/env python3
"""real_gripper_open.py — 拍照／手眼校正前把 Robotiq 2F-140 張開到全開（POS 指令 0）。★ 新檔（2026-12-14）。
依據（SPEC_R5 §11b）：模擬拍攝與剪影用開度 0；MoveIt 規劃只給手臂 6 軸 → finger_joint 預設 0＝張開 → 實機張開才與碰撞檢查模型一致。
夾爪通訊用 experiments/e2e_single_session_20261209/real/gripper_socket2.py（URCap 63352，非預期一律 raise）。
張開後驗證：OBJ＝3（到位、沒碰到東西）、PRE＝0、FLT＝0，否則 raise。⚠ 含實驗室 IP：只在本機 commit，不 push。
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "e2e_single_session_20261209" / "real"))
from gripper_socket2 import Gripper  # noqa: E402

UR_IP = os.environ.get("UR_IP") or sys.exit("請先設定環境變數 UR_IP（手臂控制器 IP），例如：UR_IP=<ip> python3 ...")


def ensure_open(ip=UR_IP, speed=128):
    g = Gripper(ip)
    try:
        before = g.state(); act_s = None
        if before["STA"] != 3:
            act_s = g.activate()
        obj, pos, sec = g.move(0, speed, 0)
        after = g.state()
        if obj != 3 or after["PRE"] != 0 or after["FLT"] != 0:
            raise RuntimeError(f"夾爪張開未到位：OBJ={obj} 狀態 {after}")
        rec = dict(before=before, activate_s=act_s, move=dict(obj=obj, pos=pos, sec=sec), after=after)
        print(f"夾爪張開：OBJ={obj} POS={pos} 用時 {sec} s", flush=True)
        return rec
    finally:
        g.close_sock()


if __name__ == "__main__":
    print(ensure_open())
