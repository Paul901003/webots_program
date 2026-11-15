#!/usr/bin/python3
"""plan_exec_sync_trace.py — 找同步版重跑「從哪一步開始分岔」（2026-11-13 使用者「好」）。
做法：沿用 plan_exec_phys_sync.py（不改其內容），把它的 _step 包一層：每次模擬前進後記錄
  模擬時間（joint_states 時間戳記）、手臂 6 軸＋兩指的角度與速度（/ur5e/joint_states）、整場物體位姿（Supervisor scene_poses）。
輸出：--trace <路徑> 存 [ [sim_t, names, pos, vel, poses], ... ]（逐步）；其餘參數與輸出同 plan_exec_phys_sync.py。
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan_exec_phys_sync as PS  # noqa: E402

LOG = []
_step0 = PS._step


def _step(nd, sec=PS.TS):
    _step0(nd, sec)
    js = nd.js
    poses = PS._SUP[0].cmd(cmd="scene_poses")["objects"]
    LOG.append([None if js is None else js.header.stamp.sec + js.header.stamp.nanosec * 1e-9,
                None if js is None else list(js.name), None if js is None else list(js.position), None if js is None else list(js.velocity),
                {o["name"]: [list(o["pos"]), list(o["rot"])] for o in poses}])


PS._step = _step

if __name__ == "__main__":
    i = sys.argv.index("--trace"); tp = Path(sys.argv[i + 1]); del sys.argv[i:i + 2]
    try:
        PS.PE.main()
    finally:
        tp.write_text(json.dumps(LOG))
