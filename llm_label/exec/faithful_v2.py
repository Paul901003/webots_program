"""faithful_v2.py — moveit_faithful_server_v2.py 的客戶端（使用者 2026-11-08 確認；faithful.py 不改）。

與 faithful.Server 的差別：物體被夾用 attach / detach 在 MoveIt 場景狀態中換身分（照 MoveIt Task Constructor 官方 pick/place demo），
  不再每次請求臨時附帶 attached；check/plan/cartesian 的狀態不含 attached（帶了 server 會報錯）。
  原因與驗證見 llm_label/experiments/moveit_fcl_dup_urdf_20261108/RESULT.md §9–§10。
其餘輔助函式（obj_msg、close_angle、pad_z_range、grasp_width…）沿用 faithful.py。
"""
import json
import subprocess
from pathlib import Path

import faithful as F

SERVER = Path(__file__).resolve().parent / "moveit_faithful_server_v2.py"


class Server(F.Server):
    def __init__(self):                       # 不呼叫 F.Server.__init__（那會啟動舊 server）
        self.p = subprocess.Popen(["/usr/bin/python3.12", str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"faithful server v2 未就緒：{line!r}")
        self.n_checks = 0

    def attach(self, oid, q, finger, link="tool0", touch_links=F.GRIPPER_LINKS):
        r = self.rpc(cmd="attach", id=oid, q=list(map(float, q)), finger=float(finger), link=link, touch_links=list(touch_links))
        if not r["ok"] or oid not in r["attached"] or oid in r["world"]:
            raise RuntimeError(f"attach {oid} 失敗：{r}")
        return r

    def detach(self, oid, q, finger, link="tool0"):
        r = self.rpc(cmd="detach", id=oid, q=list(map(float, q)), finger=float(finger), link=link)
        if not r["ok"] or oid in r["attached"] or oid not in r["world"]:
            raise RuntimeError(f"detach {oid} 失敗：{r}")
        return r

    def get_world(self):
        return self.rpc(cmd="get_world")["objects"]

    def get_attached(self):
        return self.rpc(cmd="get_attached")["objects"]

    def clear(self, n=50):
        """清空：先把所有附著物 detach（放回場景），再移除場景全部 O*，ACM 回基準。"""
        for oid, a in self.get_attached().items():
            self.rpc(cmd="detach", id=oid, q=[0.0] * 6, finger=0.0, link=a["link"])
        self.scene([], [f"O{i}" for i in range(n)]); self.acm()
