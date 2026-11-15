"""faithful_v4_box.py — faithful_v2.Server 的方塊版客戶端（使用者 2026-11-14 確認；faithful_v2.py / faithful_v3_pad.py 不改）。

規格（使用者 2026-11-14）：
  場景物體在 MoveIt 中改用直立方塊：與夾取規則相同的 BBox（grasp_g17e.BBox：水平＝stage1_poses_ik.short_axis_xy 最小外接矩形兩軸，
    z＝網格最低～最高），由 oracle 送來的網格頂點（MoveIt 底座座標）計算。每個物體兩種尺寸：原尺寸、每面外推 PAD（3 cm）。
  段落（依指令判定）：
    RRT（plan_joint）           ：場景物體全部放大；另加場景方塊 TABLE_PAD＝桌子碰撞方塊每面外推 PAD。
    直線段與姿態檢查（cartesian、check）：self.ctx 中的物體原尺寸、其餘放大；移除 TABLE_PAD。
  桌子不用 link padding：MoveIt 自碰撞一律用無 padding 的機器人（planning_scene.cpp:452-454），桌子是 URDF link，
    table_link padding 0 與 0.03 實測臨界高度相同（2026-11-14 scratchpad box_verify2.py B）。
    TABLE_PAD 與 base_link、base_link_inertia、shoulder_link 允許接觸（同 SRDF 中 table_link 的允許對），每次 acm 指令自動附加。
  每次替換方塊後重送最後一次 acm（替換＝removeObject＋add；2026-11-14 驗證：替換 3 輪後 夾爪↔物體 允許仍有效、無允許時 invalid）。
    self.ctx 由 oracle 入口設定（grasp_oracle_g17h_lazy_mm2_sgw_fast_box.py）：pick＝目標物＋支撐物；place＝夾著的物體＋B（放桌上則無 B）。
  夾著的物體：附著前先把該物體換回原尺寸，附著時 MoveIt 取場景中那份（原尺寸方塊），附著期間不再更動。
  手臂、相機、夾爪：不加 padding（物體已放大 3 cm；使用者 2026-11-14 同意採建議）。
  RRT 重新規劃：plan_joint 失敗時以相同起點、終點、場景重新規劃，最多 MAX_PLAN＝5 次（使用者 2026-11-14：檢查到不可行就要重新規劃）；
    每次嘗試記入 plan_log。
  get_world：物體是方塊，回傳「原網格頂點 × (目前方塊位姿 ∘ 原方塊位姿⁻¹)」，供 grasp_g17.place 算 placed_err（剛體位移一致性）。
3 cm 為使用者指定值，無文獻依據。⚠ 題目設計不夠嚴謹，本次只是暫時驗證。
"""
import subprocess
import time
from pathlib import Path

import numpy as np

import faithful_v2 as F2
import stage1_poses_ik as S1

SERVER = Path(__file__).resolve().parent / "moveit_faithful_server_v4_box.py"
PAD = 0.03
TABLE = "table_link"
TABLE_BOX = dict(center=[0.0, 0.0, -0.05], size=[3.0, 3.0, 0.1])   # nodup URDF table_link collision（table_mount 固定於 world 原點）
TABLE_PAD_ID = "TABLE_PAD"
TABLE_ALLOW = [[TABLE_PAD_ID, l] for l in ("base_link", "base_link_inertia", "shoulder_link")]
CMD_MODE = {"plan_joint": "rrt", "cartesian": "line", "check": "line"}
MAX_PLAN = 5                                   # RRT 失敗（找不到或被 ValidateSolution 退回）時同條件重新規劃，最多 5 次（我訂的上限，無文獻依據）
_V2 = F2.Server                               # import 時固定 v2 類別（oracle 之後會把 F2.Server 換成本類別）


def quat_from_R(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2; w = 0.25 * s
        x, y, z = (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w]); return q / np.linalg.norm(q)


def R_from_quat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class _V:                                      # short_axis_xy 只讀 .vertices
    def __init__(self, v):
        self.vertices = v


def bbox_of(V):
    """grasp_g17e.BBox 同算法：ax 列＝(短軸, 長軸, z)；回 (center, R(欄＝軸), size)。"""
    s, _ = S1.short_axis_xy(_V(V))
    ax = np.array([s, [-s[1], s[0], 0.0], [0, 0, 1.0]])
    P = V @ ax.T; lo, hi = P.min(axis=0), P.max(axis=0)
    return ax.T @ ((lo + hi) / 2), ax.T, hi - lo


class Server(_V2):
    def __init__(self):                       # 不呼叫 _V2.__init__（那會啟動 v2 server）
        self.p = subprocess.Popen(["/usr/bin/python3.12", str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"faithful server v4_box 未就緒：{line!r}")
        self.n_checks = 0
        self.mesh, self.box = {}, {}          # id → 網格頂點（底座座標）、原尺寸方塊 (center, R, size)
        self.size_now = {}                    # id → "orig" / "big"（目前 MoveIt 場景中的尺寸）
        self.world, self.attached = set(), set()
        self.ctx = set()                      # 直線段保持原尺寸的物體 id
        self.mode, self.table_pad = None, None     # table_pad：TABLE_PAD 是否在場景中
        self.n_replace = 0
        self.last_acm = None                  # 最後一次 acm 指令的 extra（替換方塊後重送）
        self.plan_log = []                    # 每次 plan_joint 的嘗試紀錄（oracle 入口每個請求清空、附到回傳）
        self._check_no_link_padding()
        self._table(False)

    # ── 低階 ──
    def _check_no_link_padding(self):
        r = _V2.rpc(self, cmd="padding", links={TABLE: 0.0})          # 順便讀回全部 link padding
        bad = {l: x for l, x in r["padding"].items() if abs(x) > 1e-12}
        if not r["ok"] or bad:
            raise RuntimeError(f"move_group 有非 0 link padding：{bad}")

    def _table(self, on):
        if on:
            m = dict(id=TABLE_PAD_ID, center=TABLE_BOX["center"], quat=[0.0, 0.0, 0.0, 1.0], size=[v + 2 * PAD for v in TABLE_BOX["size"]])
            r = _V2.rpc(self, cmd="scene_box", objects=[m], remove=[])
        else:
            r = _V2.rpc(self, cmd="scene_box", objects=[], remove=[TABLE_PAD_ID])
        if not r["ok"] or (TABLE_PAD_ID in r["world"]) != on:
            raise RuntimeError(f"TABLE_PAD {'加入' if on else '移除'}失敗：{r}")
        self.world = set(r["world"]); self.table_pad = on
        if self.last_acm is not None:
            if not _V2.rpc(self, cmd="acm", extra=self.last_acm + TABLE_ALLOW)["ok"]:
                raise RuntimeError("TABLE_PAD 後重送 ACM 失敗")

    def _box_msg(self, oid, kind):
        c, R, sz = self.box[oid]
        sz = sz + (2 * PAD if kind == "big" else 0.0)
        return dict(id=oid, center=[float(x) for x in c], quat=[float(x) for x in quat_from_R(R)], size=[float(x) for x in sz])

    def _send(self, objs, remove=()):
        r = _V2.rpc(self, cmd="scene_box", objects=[self._box_msg(o, k) for o, k in objs], remove=list(remove))
        if not r["ok"]:
            raise RuntimeError("scene_box ApplyPlanningScene 失敗")
        for o, k in objs:
            self.size_now[o] = k
        self.world = set(r["world"]); self.n_replace += len(objs)
        if self.last_acm is not None:                    # 替換＝removeObject＋add；保險起見重送最後一次 ACM（同 extra）
            if not _V2.rpc(self, cmd="acm", extra=self.last_acm + TABLE_ALLOW)["ok"]:
                raise RuntimeError("替換方塊後重送 ACM 失敗")
        return r

    def _want(self, oid):
        if self.mode == "rrt":
            return "big"
        return "orig" if oid in self.ctx else "big"

    def ensure(self, mode):
        self.mode = mode
        tp = mode == "rrt"
        if self.table_pad != tp:
            self._table(tp)
        todo = [(o, self._want(o)) for o in sorted(self.world) if o in self.box and self.size_now.get(o) != self._want(o)]
        if todo:
            self._send(todo)

    # ── 攔截 ──
    def rpc(self, **d):
        cmd = d.get("cmd")
        if cmd == "scene":
            for o in d.get("objects", []):
                V = np.asarray(o["vertices"], float)
                self.mesh[o["id"]] = V; self.box[o["id"]] = bbox_of(V)
            objs = [(o["id"], self._want(o["id"])) for o in d.get("objects", [])]
            r = self._send(objs, d.get("remove", []))
            for rid in d.get("remove", []):
                self.size_now.pop(rid, None)
            return dict(ok=True, world=r["world"])
        if cmd == "attach":
            oid = d["id"]
            if self.size_now.get(oid) != "orig":
                self._send([(oid, "orig")])
            r = _V2.rpc(self, **d)
            self.world, self.attached = set(r["world"]), set(r["attached"])
            return r
        if cmd == "detach":
            oid = d["id"]
            r = _V2.rpc(self, **d)
            self.world, self.attached = set(r["world"]), set(r["attached"])
            if oid in self.world:                        # 放回場景：形狀＝附著時的原尺寸方塊，位姿已隨手移動
                b = _V2.rpc(self, cmd="get_world_box")["objects"][oid]
                c0, R0, sz0 = self.box[oid]
                c1, R1 = np.asarray(b["center"], float), np.asarray(b["R"], float)
                if np.max(np.abs(np.asarray(b["size"], float) - sz0)) > 1e-9:
                    raise RuntimeError(f"{oid} detach 後尺寸 {b['size']} != 原尺寸 {sz0.tolist()}")
                M = R1 @ R0.T
                self.mesh[oid] = (self.mesh[oid] - c0) @ M.T + c1
                self.box[oid] = (c1, R1, sz0); self.size_now[oid] = "orig"
            return r
        if cmd == "get_world":
            out = {}
            for oid, b in _V2.rpc(self, cmd="get_world_box")["objects"].items():
                if oid == TABLE_PAD_ID:
                    continue
                c0, R0, _ = self.box[oid]
                c1, R1 = np.asarray(b["center"], float), np.asarray(b["R"], float)
                out[oid] = ((self.mesh[oid] - c0) @ (R1 @ R0.T).T + c1).tolist()
            return dict(objects=out)
        if cmd == "acm":
            self.last_acm = [list(p) for p in d.get("extra", [])]
            d = dict(d, extra=self.last_acm + TABLE_ALLOW)
        m = CMD_MODE.get(cmd)
        if m is not None:
            self.ensure(m)
        if cmd == "plan_joint":
            tries = []
            for _ in range(MAX_PLAN):
                t0 = time.perf_counter(); r = _V2.rpc(self, **d)
                tries.append(dict(ok=r["ok"], error_code=r["error_code"], planning_time=round(r.get("planning_time", 0.0), 4),
                                  wall=round(time.perf_counter() - t0, 4)))
                if r["ok"]:
                    break
            self.plan_log.append(tries)
            return dict(r, tries=len(tries))
        return _V2.rpc(self, **d)
