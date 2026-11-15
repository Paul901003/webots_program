"""faithful_v3_pad.py — faithful_v2.Server 加「依段落切換 padding」（使用者 2026-11-14 確認；faithful_v2.py 不改）。

規格（使用者 2026-11-14：3 cm；直線段保留手臂＋相機 padding；搬運段夾著的物體也要 padding；桌子不加）：
  RRT 段（plan_joint）          ：手臂 7 link＋camera_link＋夾爪 11 link＋tool0（夾著的物體沿用 tool0 的 padding）= PAD
  直線段與姿態檢查（cartesian、check）：手臂 7 link＋camera_link = PAD；夾爪 11 link、tool0 = 0
  table_link 一律不列入 → 維持 move_group 啟動值 0（每次切換讀回斷言）。
  其餘指令（scene/acm/attach/detach/fk/get_*）不切換。
依據：plan_joint 只出現在 grasp_g17f.path_f 與 grasp_g17.place 的「起點→預備點」RRT；
  cartesian 為下探/抬起/下放/退回；check 為放置姿態、開爪檢查、pick 記錄用檢查。
3 cm 為使用者指定值，無文獻依據。
MoveIt 機制（jazzy f11204b 原始碼）：見 moveit_faithful_server_v3_pad.py 說明。
"""
import subprocess
from pathlib import Path

import faithful_v2 as F2

SERVER = Path(__file__).resolve().parent / "moveit_faithful_server_v3_pad.py"
PAD = 0.03
ARM_LINKS = ["base_link_inertia", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
             "camera_link"]
GRIP_LINKS = ["robotiq_140_base_link",
              "left_outer_knuckle", "left_outer_finger", "left_inner_finger", "left_inner_finger_pad", "left_inner_knuckle",
              "right_outer_knuckle", "right_outer_finger", "right_inner_finger", "right_inner_finger_pad", "right_inner_knuckle"]
HELD_LINK = "tool0"
MODES = {"rrt": {**{l: PAD for l in ARM_LINKS}, **{l: PAD for l in GRIP_LINKS}, HELD_LINK: PAD},
         "line": {**{l: PAD for l in ARM_LINKS}, **{l: 0.0 for l in GRIP_LINKS}, HELD_LINK: 0.0}}
CMD_MODE = {"plan_joint": "rrt", "cartesian": "line", "check": "line"}
_V2 = F2.Server                               # import 時固定 v2 類別（oracle 之後會把 F2.Server 換成本類別）


class Server(_V2):
    def __init__(self):                       # 不呼叫 _V2.__init__（那會啟動 v2 server）
        self.p = subprocess.Popen(["/usr/bin/python3.12", str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"faithful server v3_pad 未就緒：{line!r}")
        self.n_checks = 0
        self.mode = None
        self.n_switch = {"rrt": 0, "line": 0}
        self.set_mode("line")

    def set_mode(self, mode):
        want = MODES[mode]
        r = _V2.rpc(self, cmd="padding", links=want)
        got = r["padding"]
        if not r["ok"]:
            raise RuntimeError(f"padding {mode} ApplyPlanningScene 失敗")
        bad = {l: (v, got.get(l)) for l, v in want.items() if got.get(l) is None or abs(got[l] - v) > 1e-12}
        if bad:
            raise RuntimeError(f"padding {mode} 讀回不符：{bad}")
        if abs(got.get("table_link", -1.0)) > 1e-12:
            raise RuntimeError(f"table_link padding 不是 0：{got.get('table_link')}")
        others = {l: v for l, v in got.items() if l not in want and l != "table_link" and abs(v) > 1e-12}
        if others:
            raise RuntimeError(f"未列出的 link padding 非 0：{others}")
        self.mode = mode; self.n_switch[mode] += 1
        return got

    def rpc(self, **d):
        m = CMD_MODE.get(d.get("cmd"))
        if m is not None and m != self.mode:
            self.set_mode(m)
        return _V2.rpc(self, **d)
