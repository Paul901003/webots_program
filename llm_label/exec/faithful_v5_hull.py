"""faithful_v5_hull.py — faithful_v4_box.Server 的 hull 版（使用者 2026-11-22：hull 已過估，除桌子外不加安全距離；MoveIt 也換 hull）。★ 新檔；faithful_v4_box.py 不改。
同一個 server（moveit_faithful_server_v4_box.py）。差別：
  場景物體＝oracle 送來的網格本身（v2 "scene" 指令，三角網格），不轉方塊、不放大（RRT 與直線段都原形狀）。
  桌子：照舊（RRT 加 TABLE_PAD＝桌子碰撞方塊每面外推 3 cm；直線段與 check 不加）。
  attach／detach：網格直接附著；detach 後用 v2 get_world 取回目前頂點（底座座標）。get_world＝v2 get_world（去掉 TABLE_PAD）。
  self.box 仍由網格頂點算（bbox_of），供 oracle 其他仍用 S.box 的地方（放置規則等）。
"""
import numpy as np

import faithful_v4_box as F4

_V2 = F4._V2


class Server(F4.Server):
    def _want(self, oid):
        return "orig"

    def _send_mesh(self, objs, remove=()):
        r = _V2.rpc(self, cmd="scene", objects=objs, remove=list(remove))
        if not r["ok"]:
            raise RuntimeError("scene（網格）ApplyPlanningScene 失敗")
        for o in objs:
            self.size_now[o["id"]] = "orig"
        self.world = set(r["world"]); self.n_replace += len(objs)
        if self.last_acm is not None:
            if not _V2.rpc(self, cmd="acm", extra=self.last_acm + (F4.TABLE_ALLOW if self.table_pad else []))["ok"]:
                raise RuntimeError("替換網格後重送 ACM 失敗")
        return r

    def ensure(self, mode):
        self.mode = mode
        tp = mode == "rrt"
        if self.table_pad != tp:
            self._table(tp)

    def rpc(self, **d):
        cmd = d.get("cmd")
        if cmd == "scene":
            for o in d.get("objects", []):
                V = np.asarray(o["vertices"], float)
                self.mesh[o["id"]] = V; self.box[o["id"]] = F4.bbox_of(V)
            r = self._send_mesh(d.get("objects", []), d.get("remove", []))
            for rid in d.get("remove", []):
                self.size_now.pop(rid, None); self.mesh.pop(rid, None); self.box.pop(rid, None)
            return dict(ok=True, world=r["world"])
        if cmd == "attach":
            r = _V2.rpc(self, **d)
            self.world, self.attached = set(r["world"]), set(r["attached"])
            return r
        if cmd == "detach":
            oid = d["id"]
            r = _V2.rpc(self, **d)
            self.world, self.attached = set(r["world"]), set(r["attached"])
            if oid in self.world:
                V = np.asarray(_V2.rpc(self, cmd="get_world")["objects"][oid], float)
                if V.shape != self.mesh[oid].shape:
                    raise RuntimeError(f"{oid} detach 後頂點數 {V.shape} ≠ 原 {self.mesh[oid].shape}")
                self.mesh[oid] = V; self.box[oid] = F4.bbox_of(V); self.size_now[oid] = "orig"
            return r
        if cmd == "get_world":
            out = {k: v for k, v in _V2.rpc(self, cmd="get_world")["objects"].items() if k != F4.TABLE_PAD_ID}
            return dict(objects=out)
        return F4.Server.rpc(self, **d)
