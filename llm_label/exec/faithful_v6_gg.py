"""faithful_v6_gg.py — G-G／出題用 MoveIt 客戶端：每個物體在 MoveIt 中的形狀與幾何檢查（grasp_gg_o4）相同（使用者 2026-11-24「改用一樣形狀我沒意見」、
「換網格的用處是要有安全距離」；採 (i)）＋ 夾著東西時夾爪朝下（faithful_v5_round_down.DownMixin）。★ 新檔；faithful_v5_round.py 等不改。
server＝moveit_faithful_server_v5_round_down.py（＝v5_round 複本＋path_down）。

形狀（依 grasp_gg_o4.CTX：x＝本次夾取的目標／放置時夾著的物體，S＝支撐物／目的物；CTX 由 oracle 入口每個請求設定）：
| 段落 | x | S（支撐物／目的物） | 其他物體 | 夾著的物體（附著） |
| RRT（plan_joint，含起終點預檢） | 外框方塊 ⊕ 3 cm | 外框方塊 ⊕ 3 cm | 外框方塊 ⊕ 3 cm | GT 網格 |
| 直線段＋姿勢檢查（cartesian、check） | GT 網格（0） | 原尺寸外框方塊 Oj ＋ 方塊 ⊕ 5 mm（另一物體 PAD_Oj） | 外框方塊 ⊕ 3 cm | GT 網格 |
S 用兩個物體（2026-11-24 改，寫成後第一次單場景測試 stkb4_scene0060 351acb10ef 發現）：
  5 mm 是夾爪／手臂對支撐物、目的物的距離；夾著的物體本來就要貼著支撐物（抬起起點）或放到目的物上方 0.1 mm（放開高度規則）。
  只放 ⊕ 5 mm 一個物體 → 放置姿勢「夾著的 O0 碰目的物 O3」被判碰撞。
  → Oj＝原尺寸方塊（所有東西都檢查）；PAD_Oj＝方塊 ⊕ 5 mm，ACM 允許「夾著的物體 ↔ PAD_*」、「table_link ↔ PAD_*」（桌子 link 與場景物體本來就允許）。
  夾爪、手臂對 PAD_Oj 照常檢查 → 夾爪離 S ≥ 5 mm；夾著的物體只對 Oj 原尺寸方塊檢查。
  回傳的接觸名稱 PAD_Oj 一律改寫成 Oj（呼叫端 grasp_llm3._objs_in 只認 O 編號）。
「⊕ r」＝faithful_v5_round.prims_round(r)；外框方塊＝faithful_v4_box.bbox_of(網格頂點)，與 grasp_gg_o4.box_shape 同一函式。
CTX 沒設（例 home_check）→ 全部物體 ⊕ 3 cm。CTX 有設時斷言 self.ctx（box 版入口設的直線段原尺寸集合）＝{x}∪S。
桌子、RRT 重試 5 次、起終點預檢：同 faithful_v5_round。
"""
import numpy as np

import faithful_v4_box as F4
import faithful_v5_round as F5R
import faithful_v5_round_down as FD
import grasp_gg_o4 as O4

_V2 = F4._V2
KINDS = ("big", "sup", "mesh")
PADP = "PAD_"
if abs(O4.R_OTH - F4.PAD) > 1e-12 or abs(O4.R_SUP - 0.005) > 1e-12:
    raise RuntimeError("間距常數不符")


def _rename(x):
    """回傳結構中接觸名稱 PAD_Oj → Oj。"""
    if isinstance(x, dict):
        return {k: (_rename(v) if k in ("results", "contacts") else v) for k, v in x.items()}
    if isinstance(x, list):
        return [_rename(v) if isinstance(v, (list, dict)) else (v[len(PADP):] if isinstance(v, str) and v.startswith(PADP) else v) for v in x]
    return x


class GGServer(F5R.Server):
    def __init__(self):
        FD._init(self, FD.HERE / "moveit_faithful_server_v5_round_down.py")
        self.faces = {}

    def _pads(self):
        return sorted(o for o in self.world if o.startswith(PADP))

    def _acm_send(self):
        extra = list(self.last_acm or []) + F4.TABLE_ALLOW
        extra += [[F4.TABLE, p] for p in self._pads()] + [[a, p] for a in sorted(self.attached) for p in self._pads()]
        if not _V2.rpc(self, cmd="acm", extra=extra)["ok"]:
            raise RuntimeError("ACM 送出失敗")

    # ── 形狀選擇 ──
    def _want(self, oid):
        if self.mode == "rrt" or not O4.CTX:
            return "big"
        x, S = O4.CTX["x"], O4.CTX["S"]
        want_ctx = {f"O{x}"} | {f"O{s}" for s in S}
        if self.ctx != want_ctx:
            raise RuntimeError(f"直線段 ctx {sorted(self.ctx)} ≠ CTX {sorted(want_ctx)}")
        z = int(oid[1:])
        return "mesh" if z == x else ("sup" if z in S else "big")

    def _send(self, objs, remove=()):
        objs = list(objs)
        for o, k in objs:
            if k not in KINDS:
                raise RuntimeError(f"未知形狀 {k}")
        rm = list(remove) + [PADP + o for o in remove if PADP + o in self.world] \
            + [PADP + o for o, k in objs if k != "sup" and PADP + o in self.world]
        prim = []
        for o, k in objs:
            if k == "big":
                prim.append(dict(id=o, prims=F5R.prims_round(*self.box[o], r=F4.PAD)))
            elif k == "sup":
                prim += [dict(id=o, prims=F5R.prims_box(*self.box[o])), dict(id=PADP + o, prims=F5R.prims_round(*self.box[o], r=O4.R_SUP))]
        mesh = [o for o, k in objs if k == "mesh"]
        r = None
        if rm or prim:
            r = _V2.rpc(self, cmd="scene_prims", remove=rm, objects=prim)
            if not r["ok"]:
                raise RuntimeError("scene_prims ApplyPlanningScene 失敗")
        if mesh:
            r = _V2.rpc(self, cmd="scene", remove=[], objects=[dict(id=o, vertices=self.mesh[o].tolist(), faces=self.faces[o]) for o in mesh])
            if not r["ok"]:
                raise RuntimeError("scene（網格）ApplyPlanningScene 失敗")
        for o, k in objs:
            self.size_now[o] = k
        if r is not None:
            self.world = set(r["world"])
        self.n_replace += len(objs)
        if self.last_acm is not None:
            self._acm_send()
        return r if r is not None else dict(ok=True, world=sorted(self.world))

    def clear(self, n=50):
        F5R.Server.clear(self, n)
        if self._pads():
            r = _V2.rpc(self, cmd="scene_prims", remove=self._pads(), objects=[])
            self.world = set(r["world"])
        if self._pads():
            raise RuntimeError(f"clear 後仍有 {self._pads()}")

    # ── 攔截 ──
    def rpc(self, **d):
        cmd = d.get("cmd")
        if cmd == "scene":
            for rid in d.get("remove", []):                  # 先刪再記（同 faithful_v5_hull_fix 的修正）
                for D_ in (self.size_now, self.mesh, self.box, self.faces):
                    D_.pop(rid, None)
            for o in d.get("objects", []):
                V = np.asarray(o["vertices"], float)
                self.mesh[o["id"]] = V; self.box[o["id"]] = F4.bbox_of(V); self.faces[o["id"]] = [list(map(int, f)) for f in o["faces"]]
            r = self._send([(o["id"], self._want(o["id"])) for o in d.get("objects", [])], d.get("remove", []))
            return dict(ok=True, world=sorted(o for o in r["world"] if not o.startswith(PADP)))
        if cmd == "acm":
            self.last_acm = [list(p) for p in d.get("extra", [])]
            self._acm_send()
            return dict(ok=True)
        if cmd == "attach":
            oid = d["id"]
            if self.size_now.get(oid) != "mesh":
                self._send([(oid, "mesh")])
            r = _V2.rpc(self, **d)
            self.world, self.attached = set(r["world"]), set(r["attached"])
            if self.last_acm is not None:
                self._acm_send()
            return dict(r, world=sorted(o for o in r["world"] if not o.startswith(PADP)))
        if cmd == "detach":
            oid = d["id"]
            r = _V2.rpc(self, **d)
            self.world, self.attached = set(r["world"]), set(r["attached"])
            if oid in self.world:                            # 放回場景：形狀＝附著時的 GT 網格，位姿已隨手移動
                V = np.asarray(_V2.rpc(self, cmd="get_world")["objects"][oid], float)
                if V.shape != self.mesh[oid].shape:
                    raise RuntimeError(f"{oid} detach 後頂點數 {V.shape} ≠ 原 {self.mesh[oid].shape}")
                self.mesh[oid] = V; self.box[oid] = F4.bbox_of(V); self.size_now[oid] = "mesh"
            if self.last_acm is not None:
                self._acm_send()
            return dict(r, world=sorted(o for o in r["world"] if not o.startswith(PADP)))
        if cmd == "get_world":                               # 只會移動的是附著過的物體；其餘頂點＝送進來的網格
            got = _V2.rpc(self, cmd="get_world")["objects"]
            out = {}
            for oid in self.world:
                if oid == F4.TABLE_PAD_ID or oid.startswith(PADP):
                    continue
                out[oid] = got[oid] if self.size_now.get(oid) == "mesh" else self.mesh[oid].tolist()
            return dict(objects=out)
        return _rename(F5R.Server.rpc(self, **d))


class Server(FD.DownMixin, GGServer):
    _BASE = GGServer
