"""faithful_v5_round_down.py — 「夾著東西時夾爪朝下」的 MoveIt 客戶端（SPEC_carry_gripper_down.md；使用者 2026-11-24「要加入 夾著東西就是夾爪朝下」
「PP當然要夾爪向下」；容差用 MoveIt 教學值 0.1 rad）。★ 新檔；faithful_v5_round.py／faithful_v5_hull_fix.py 不改。
兩個類別，共用 DownMixin（同一段程式）：
  Server     ＝faithful_v5_round.Server（G-G）＋ DownMixin，server＝moveit_faithful_server_v5_round_down.py
  ServerHull ＝faithful_v5_hull_fix.Server（P-P）＋ DownMixin，server＝moveit_faithful_server_v4_box_down.py
  兩個 server 都是原 server 的 cp 複本＋plan_joint 的 "path_down"（逐字相同的一段）。
DownMixin：plan_joint 且起點 finger > 0（＝夾著東西的 RRT 段；oracle 中只有 grasp_oracle_pp_lazyapproach.place2 的 rrt_to_prep）→ 請求加 path_down＝TOL：
    tool0 z 軸對 world −z，繞 x、y 各 ≤ TOL（XYZ 歐拉角），繞垂直軸不限 → 傾斜（tool0 z 與 −z 夾角）≤ TILT_MAX＝acos(cos² TOL)＝8.096°。
  其他 plan_joint（沒夾東西）、cartesian、check：與原類別完全相同。
  檢查（不過 raise）：
    1. 請求前：起點、終點傾斜 ≤ START_MAX（0.5°；o3b 實測起終點最大 0.18°）。同時確認 tool0 z 就是夾爪方向（不是的話起點會差約 90°）。
    2. 規劃成功後：整條路徑相鄰點線性內插（grasp_oracle_pp_lazyapproach._densify，間距＝move_group 檢查間隔 LLM_LVSF×22π）逐點傾斜 ≤ TILT_MAX＋1e-9。
       傾斜用官方 UR5e 鏈：tool0＝ik_ur5e_official.tool_slot_official(q) @ Gripper.X（X＝toolSlot→tool0，與 MoveIt FK 差 5.4e-10）。
  記錄：self.down_log 每次夾著的 plan_joint 一筆；回傳 r 多 down_tilt_max_deg。
"""
import math
import subprocess
from pathlib import Path

import numpy as np

import faithful_v4_box as F4
import faithful_v5_round as F5R
import faithful_v5_hull_fix as F5X

HERE = Path(__file__).resolve().parent
TOL = 0.1                                            # rad，MoveIt 2 教學 move_group_interface_tutorial.cpp 路徑約束範例值
TILT_MAX = math.acos(math.cos(TOL) ** 2)             # x、y 各 ≤ TOL 時 z 軸最大傾斜（rad）
START_MAX = math.radians(0.5)


def tilt(q_deg):
    """tool0 z 軸與 world −z 的夾角（rad）。"""
    import grasp_oracle_g17h_lazy_mm2_sgw_fast_round_official as OFF
    import ik_ur5e_official as IKO
    T = IKO.tool_slot_official(np.radians(np.asarray(q_deg, float))) @ OFF._ST["Gr"].X
    return math.acos(float(np.clip(-T[2, 2], -1.0, 1.0)))


def _init(self, server):
    """同 faithful_v4_box.Server.__init__／faithful_v5_round.Server.__init__（兩者相同），只換 server 檔。"""
    self.p = subprocess.Popen(["/usr/bin/python3.12", str(server)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    line = self.p.stdout.readline().strip()
    if line != "READY":
        raise RuntimeError(f"faithful server {server.name} 未就緒：{line!r}")
    self.n_checks = 0
    self.mesh, self.box = {}, {}
    self.size_now = {}
    self.world, self.attached = set(), set()
    self.ctx = set()
    self.mode, self.table_pad = None, None
    self.n_replace = 0
    self.last_acm = None
    self.plan_log = []
    self.down_log = []
    self._check_no_link_padding()
    self._table(False)


class DownMixin:
    _BASE = None

    def rpc(self, **d):
        if d.get("cmd") != "plan_joint" or not float(d["start"].get("finger", 0.0)) > 0.0:
            return self._BASE.rpc(self, **d)
        import grasp_oracle_pp_lazyapproach as LA
        t_s, t_g = tilt(d["start"]["q"]), tilt(d["goal_deg"])
        if t_s > START_MAX or t_g > START_MAX:
            raise RuntimeError(f"夾著的 RRT 起點／終點不朝下：{math.degrees(t_s):.3f}° / {math.degrees(t_g):.3f}°（或 tool0 z 不是夾爪方向）")
        r = self._BASE.rpc(self, **dict(d, path_down=TOL))
        rec = dict(tilt_start_deg=math.degrees(t_s), tilt_goal_deg=math.degrees(t_g), ok=r["ok"], error_code=r.get("error_code"),
                   precheck=r.get("precheck"), tries=r.get("tries"))
        if r["ok"]:
            Q = LA._densify(r["points"])
            mx = max(tilt(q) for q in Q)
            rec.update(n_points=len(r["points"]), n_dense=len(Q), tilt_max_deg=math.degrees(mx))
            if mx > TILT_MAX + 1e-9:
                raise RuntimeError(f"夾著的 RRT 路徑傾斜 {math.degrees(mx):.3f}° > 上限 {math.degrees(TILT_MAX):.3f}°")
            r = dict(r, down_tilt_max_deg=math.degrees(mx))
        self.down_log.append(rec)
        return r


class Server(DownMixin, F5R.Server):                 # G-G
    _BASE = F5R.Server

    def __init__(self):
        _init(self, HERE / "moveit_faithful_server_v5_round_down.py")


class ServerHull(DownMixin, F5X.Server):             # P-P
    _BASE = F5X.Server

    def __init__(self):
        _init(self, HERE / "moveit_faithful_server_v4_box_down.py")


if F4.MAX_PLAN != 5 or abs(math.degrees(TILT_MAX) - 8.0961) > 1e-3:
    raise RuntimeError("常數不符")
if F4.SERVER.name != "moveit_faithful_server_v4_box.py" or F5R.SERVER.name != "moveit_faithful_server_v5_round.py":
    raise RuntimeError("原 server 檔名不符（複本來源）")
