#!/usr/bin/python3
"""phys_slip_trace.py — 找 stkb6_scene0245#0 叉子在哪一刻滑掉（使用者 2026-11-15「好」）。⚠ 題目設計不夠嚴謹，暫時驗證。
執行流程完全沿用 plan_exec_phys.py（--nosync）或 plan_exec_phys_sync.py（預設），兩檔都不改；只多記錄三樣，存 --rec <路徑>：
  · sup：Supervisor 每個模擬步的整場物體位姿＋接觸點數（需 llm_label/ros2/grasp_webots_rec_launch.py；track_start 時 rec_start、track_get 前 rec_get）；
  · effort：/ur5e/gripper_effort 全部訊息（[sim_t, 左角, 右角, 左力矩, 右力矩, …]，同 grasp_phys_ros2.N.trace 內容，但整題都記）；
  · js：/ur5e/joint_states 全部訊息（[stamp, names, positions]）——檢查手臂是否照路徑走。
另存該題 row["timing"]（各段送出／完成的模擬時間）於主輸出（plan_exec_phys 原樣）。
"""
import json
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


rp = pop("--rec", True); nosync = pop("--nosync")
if not rp:
    raise SystemExit("需要 --rec")
if nosync:
    import plan_exec_phys as PE
else:
    import plan_exec_phys_sync as PS
    PE = PS.PE
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Float64MultiArray  # noqa: E402

REC = dict(sup=None, effort=[], js=[])
_init0 = PE.N.__init__


def _init(self):
    _init0(self)
    self.create_subscription(Float64MultiArray, "/ur5e/gripper_effort", lambda m: REC["effort"].append(list(m.data)), 1000)
    self.create_subscription(JointState, "/ur5e/joint_states",
                             lambda m: REC["js"].append([m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, list(m.name), list(m.position)]), 1000)


PE.N.__init__ = _init
_cmd0 = PE.Sup.cmd


def cmd(self, **d):
    if d.get("cmd") == "track_get":
        r = _cmd0(self, cmd="rec_get")
        if not r.get("ok") or not r["rows"]:
            raise RuntimeError("rec_get 無資料")
        REC["sup"] = r["rows"]
    r = _cmd0(self, **d)
    if d.get("cmd") == "track_start" and not _cmd0(self, cmd="rec_start").get("ok"):
        raise RuntimeError("rec_start 失敗")
    return r


PE.Sup.cmd = cmd
if __name__ == "__main__":
    try:
        PE.main()
    finally:
        Path(rp).write_text(json.dumps(dict(meta=dict(nosync=bool(nosync), n_sup=None if REC["sup"] is None else len(REC["sup"]),
                                                      n_effort=len(REC["effort"]), n_js=len(REC["js"])), **REC)))
