#!/usr/bin/python3
"""phys_repro_trace.py — 重跑不一致原因實驗用的執行包裝（使用者 2026-11-15「好」）。⚠ 題目設計不夠嚴謹，暫時驗證。
沿用 plan_exec_sync_trace.py 的逐步記錄（同 plan_exec_phys_sync.py 同步步進；不改兩檔），另加：
  · 每次 home() 開頭（remove_scene 指令）在記錄中插入 ["MARK", n]，用來把同一程序內連跑的多題切開；
  · --reset：每次 home() 開頭先送 reset_robot（需 llm_label/ros2/grasp_webots_reset_launch.py：UR5E loadState("__init__")＋resetPhysics）；
  · --perturb-rad x：HOME 的 shoulder_pan 加 x rad（plan_exec_phys.HOME，度）；
  · --nosync：改用不同步的 plan_exec_phys.py（無逐步記錄，只有 plan_exec_phys 輸出的每步位姿）。
其餘參數（--tasks、--out、--traj-src、--lift-check、--fast）原樣交給 plan_exec_phys.main。
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def pop(flag, val=False):
    if flag not in sys.argv:
        return None
    i = sys.argv.index(flag)
    if val:
        v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return v
    del sys.argv[i]; return True


tp = pop("--trace", True); reset = pop("--reset"); pert = pop("--perturb-rad", True); nosync = pop("--nosync")
if nosync:
    import plan_exec_phys as PE
    import grasp_phys_ros2 as GP
    LOG = None
else:
    import plan_exec_sync_trace as TR
    PE, GP, LOG = TR.PS.PE, TR.PS.GP, TR.LOG
if pert:
    PE.HOME = list(PE.HOME); PE.HOME[0] += math.degrees(float(pert))
_cmd0 = GP.Sup.cmd
NMARK = [0]


def cmd(self, **d):
    if d.get("cmd") == "remove_scene":
        if LOG is not None:
            LOG.append(["MARK", NMARK[0]])
        NMARK[0] += 1
        if reset:
            r = _cmd0(self, cmd="reset_robot")
            if not r.get("ok"):
                raise RuntimeError(f"reset_robot 失敗：{r}")
    return _cmd0(self, **d)


GP.Sup.cmd = cmd
if __name__ == "__main__":
    try:
        PE.main()
    finally:
        if tp and LOG is not None:
            Path(tp).write_text(json.dumps(dict(meta=dict(reset=bool(reset), perturb_rad=pert, nosync=bool(nosync), home_deg=PE.HOME), log=LOG)))
