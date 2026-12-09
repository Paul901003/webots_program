"""faithful_v7_gg.py — ＝faithful_v6_gg.Server，只改直線段中「其他物體」的放法（使用者 2026-11-24 選 (b)：3 cm 只套用夾爪／手臂；
夾著的物體在直線抬起、直線下放時對其他物體間距 0；RRT 與預備點照舊 3 cm）。★ 新檔；faithful_v6_gg.py 不改。
緣由：篩題 v5 第 1 批 nb3_scene0094、nb3_scene0221 抬起第 1 步就失敗——A 原本離鄰居外框方塊 28.3／20.9 mm（< 3 cm），
  夾起的那一刻夾著的 A 就在鄰居的 ⊕3 cm 內（RESULT_o4_checks.md §14）。
| 段落 | x | S（支撐物／目的物） | 其他物體 | 夾著的物體 |
| RRT（plan_joint，含起終點預檢） | 方塊 ⊕ 3 cm | 方塊 ⊕ 3 cm | 方塊 ⊕ 3 cm | GT 網格（對全部 ⊕3 cm 檢查） |
| 直線段＋姿勢檢查 | GT 網格 | 原尺寸方塊 Oj ＋ PAD_Oj（⊕ 5 mm） | **原尺寸方塊 Oz ＋ PAD_Oz（⊕ 3 cm）** | GT 網格（只對原尺寸方塊檢查） |
PAD_* 的 ACM（同 v6）：只允許夾著的物體與 table_link 碰 → 夾爪／手臂對其他物體 ≥ 3 cm、對 S ≥ 5 mm；夾著的物體對其他物體、S 只要不碰原尺寸方塊。
"""
import faithful_v4_box as F4
import faithful_v5_round as F5R
import faithful_v5_round_down as FD
import faithful_v6_gg as F6
import grasp_gg_o4 as O4

_V2 = F4._V2
KINDS = ("big", "sup", "oth", "mesh")
PADP = F6.PADP


class GGServer7(F6.GGServer):
    def _want(self, oid):
        k = F6.GGServer._want(self, oid)
        return "oth" if (k == "big" and self.mode != "rrt" and O4.CTX) else k

    def _send(self, objs, remove=()):
        objs = list(objs)
        for o, k in objs:
            if k not in KINDS:
                raise RuntimeError(f"未知形狀 {k}")
        rm = list(remove) + [PADP + o for o in remove if PADP + o in self.world] \
            + [PADP + o for o, k in objs if k not in ("sup", "oth") and PADP + o in self.world]
        prim = []
        for o, k in objs:
            if k == "big":
                prim.append(dict(id=o, prims=F5R.prims_round(*self.box[o], r=F4.PAD)))
            elif k in ("sup", "oth"):
                prim += [dict(id=o, prims=F5R.prims_box(*self.box[o])),
                         dict(id=PADP + o, prims=F5R.prims_round(*self.box[o], r=(O4.R_SUP if k == "sup" else O4.R_OTH)))]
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


class Server(FD.DownMixin, GGServer7):
    _BASE = GGServer7
