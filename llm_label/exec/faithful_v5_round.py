"""faithful_v5_round.py — faithful_v4_box.Server 的圓角方塊版客戶端（使用者 2026-11-15「好」）。faithful_v4_box.py 不改。
與 v4 的差別（只有三項）：
  1. 放大的物體＝原尺寸方塊 ⊕ 半徑 PAD 球（圓角方塊，歐式距離 PAD）：3 個單軸加長方塊＋12 圓柱＋8 球（moveit_faithful_server_v5_round 的 scene_prims）。
     原尺寸物體＝單一方塊 primitive（get_world_box 仍可讀回）。驗證：scratchpad round_verify.py（8 方向臨界 30.00–30.02 mm）。
     桌子 TABLE_PAD 不變（每面外推 PAD 的方塊；桌面遠大於夾爪，只有頂面有作用，頂面外推＝歐式距離）。
  2. 外層重試 MAX_PLAN＝5 保留（同 v4；使用者 2026-11-14「檢查到不可行就要重新規劃」）。更正：曾誤以為 MoveIt 內部 num_planning_attempts＝10
     可取代外層重試——讀 MoveIt 2.12.4 model_based_planning_context.cpp:848-946＋OMPL 1.7.0 ParallelPlan.cpp：10 個 RRT（4 執行緒）的解
     合成一條路徑，ValidateSolution 只檢查這一條，被退回即整個請求失敗（實測 stkb4_scene0389#2 第 1 次 99999、第 2 次成功）。
  3. plan_joint 前先在 RRT 場景（全部圓角＋TABLE_PAD）檢查起點、終點：任一無效 → 不呼叫規劃器，回
     ok=False、error_code＝MoveIt 碼（START_STATE_IN_COLLISION −10 / GOAL_IN_COLLISION −12）、precheck＝"start_invalid"/"goal_invalid"、contacts。
其餘（段落模式、接觸物體 self.ctx 原尺寸、附著用原尺寸、ACM 重送）同 v4。PAD＝3 cm 為使用者指定。⚠ 題目設計不夠嚴謹，暫時驗證。
"""
import subprocess
import time
from pathlib import Path

import numpy as np

import faithful_v4_box as F4

SERVER = Path(__file__).resolve().parent / "moveit_faithful_server_v5_round.py"
PAD = F4.PAD
_V2 = F4._V2


def prims_box(c, R, sz):
    return [dict(type="box", center=[float(x) for x in c], quat=[float(x) for x in F4.quat_from_R(R)], dims=[float(x) for x in sz])]


def prims_round(c, R, sz, r=PAD):
    """方塊（中心 c、R 欄＝軸、邊長 sz）⊕ 半徑 r 球。圓柱 dims＝[高, 半徑]、軸＝primitive z。"""
    c, R, sz = np.asarray(c, float), np.asarray(R, float), np.asarray(sz, float)
    h = sz / 2; out = []
    for i in range(3):
        s = sz.copy(); s[i] += 2 * r; out += prims_box(c, R, s)
    for i in range(3):
        j, k = [a for a in range(3) if a != i]
        Rc = np.stack([R[:, j], R[:, k], R[:, i]], axis=1)
        if np.linalg.det(Rc) < 0:
            Rc = np.stack([R[:, k], R[:, j], R[:, i]], axis=1)
        q = [float(x) for x in F4.quat_from_R(Rc)]
        for sj in (-1, 1):
            for sk in (-1, 1):
                out.append(dict(type="cylinder", center=[float(x) for x in c + R[:, j] * sj * h[j] + R[:, k] * sk * h[k]], quat=q,
                                dims=[float(sz[i]), r]))
    for a in (-1, 1):
        for b in (-1, 1):
            for e in (-1, 1):
                out.append(dict(type="sphere", center=[float(x) for x in c + R @ (np.array([a, b, e]) * h)], dims=[r]))
    return out


def _check_quat():
    """quat_from_R 對圓柱用的旋轉也要正確（round-trip）。"""
    rng = np.random.default_rng(0)
    for _ in range(50):
        A = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        if np.linalg.det(A) < 0:
            A[:, 0] *= -1
        if np.max(np.abs(F4.R_from_quat(F4.quat_from_R(A)) - A)) > 1e-9:
            raise RuntimeError("quat_from_R round-trip 失敗")


_check_quat()


class Server(F4.Server):
    def __init__(self):                       # 同 F4.Server.__init__，只換 server 檔
        self.p = subprocess.Popen(["/usr/bin/python3.12", str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"faithful server v5_round 未就緒：{line!r}")
        self.n_checks = 0
        self.mesh, self.box = {}, {}
        self.size_now = {}
        self.world, self.attached = set(), set()
        self.ctx = set()
        self.mode, self.table_pad = None, None
        self.n_replace = 0
        self.last_acm = None
        self.plan_log = []
        self._check_no_link_padding()
        self._table(False)

    def _obj_msg(self, oid, kind):
        c, R, sz = self.box[oid]
        return dict(id=oid, prims=prims_round(c, R, sz) if kind == "big" else prims_box(c, R, sz))

    def _send(self, objs, remove=()):
        r = _V2.rpc(self, cmd="scene_prims", objects=[self._obj_msg(o, k) for o, k in objs], remove=list(remove))
        if not r["ok"]:
            raise RuntimeError("scene_prims ApplyPlanningScene 失敗")
        for o, k in objs:
            self.size_now[o] = k
        self.world = set(r["world"]); self.n_replace += len(objs)
        if self.last_acm is not None:
            if not _V2.rpc(self, cmd="acm", extra=self.last_acm + F4.TABLE_ALLOW)["ok"]:
                raise RuntimeError("替換物體後重送 ACM 失敗")
        return r

    def rpc(self, **d):
        if d.get("cmd") != "plan_joint":
            return super().rpc(**d)
        self.ensure("rrt")
        f = d["start"]["finger"]
        a, b = _V2.rpc(self, cmd="check", states=[dict(q=d["start"]["q"], finger=f), dict(q=d["goal_deg"], finger=f)])["results"]
        if not a["valid"] or not b["valid"]:
            bad, code, st = ("start_invalid", -10, a) if not a["valid"] else ("goal_invalid", -12, b)
            r = dict(ok=False, error_code=code, precheck=bad, contacts=st["contacts"][:6], planning_time=0.0, points=[], times=[])
            self.plan_log.append([dict(ok=False, error_code=code, precheck=bad, planning_time=0.0, wall=0.0)])
            return r
        tries = []
        for _ in range(F4.MAX_PLAN):
            t0 = time.perf_counter(); r = _V2.rpc(self, **d)
            tries.append(dict(ok=r["ok"], error_code=r["error_code"], planning_time=round(r.get("planning_time", 0.0), 4),
                              wall=round(time.perf_counter() - t0, 4)))
            if r["ok"]:
                break
        self.plan_log.append(tries)
        return dict(r, tries=len(tries))
