#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_blocker_lift_oracle.py — SPEC_blocker_feedback_stats.md §2-B 重跑部分的診斷外層（使用者 2026-12-09「都跑」）。★ 新檔；oracle 不改。
＝原樣執行 P-P range0p2 規劃實際用的 oracle（build_meta.oracle＝…_exact_bbox_rangemax.py，runpy，__main__），只加一個掛鉤：
  import 掛鉤在 faithful_v5_round_down 載入後，把 ServerHull.rpc 包一層（不 import 任何鏈上模組、不改載入順序）：
  cartesian 呼叫且 start.finger > 0（＝夾著物體的直線段；夾取的 lift 段）且 ok＝False 時，在同一時刻（同 attach、同 ACM）診斷停下原因：
    last＝回傳的最後一點（沒有點則起點）；方向＝waypoint − FK(last) 的 tool0 位置；沿方向 2、4、6、8、10 mm（eef_step＝10 mm 內）
    各取 toolSlot 位姿（Webots FK 的 last 平移），stage1c_moveit.ik_all 以 last 為種子求解，取最近解，S.check（MoveIt 碰撞）；
    第一個不合法的狀態記下 contacts（MoveIt 碰撞對）就停。IK 無解記 ik=False。
  原本的回傳值原封不動交回 oracle（診斷不改結果；額外的 check 只會讓 n_checks 變多）。
結束時把診斷寫到環境變數 DIAG_OUT 指定的檔（已存在 raise）。
"""
import atexit
import importlib.abc
import importlib.machinery
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np

EXEC = Path(__file__).resolve().parents[2] / "exec"
sys.path.insert(0, str(EXEC))
ENTRY = EXEC / "grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down_exact_bbox_rangemax.py"
OUT = Path(os.environ["DIAG_OUT"])
if OUT.exists():
    raise FileExistsError(OUT)
STEPS = (0.002, 0.004, 0.006, 0.008, 0.010)
LOG, STAT = [], dict(patched=False, n_rpc=0, n_cart_finger=0)


def diag(self, d, r):
    import stage1c_moveit as SC
    fin = float(d["start"]["finger"]); pts = r.get("points") or []
    last = list(map(float, pts[-1] if pts else d["start"]["q"]))
    p_last = np.array(self.fk(last, fin, ["tool0"])["tool0"][:3], float)
    w = np.array(d["waypoints"][-1][:3], float); dv = w - p_last; L = float(np.linalg.norm(dv))
    out = dict(fraction=r.get("fraction"), error_code=r.get("error_code"), n_points=len(pts), finger=fin,
               start_q=d["start"]["q"], last_q=last, tool0_last=p_last.tolist(), waypoint=w.tolist(), remaining_m=L, steps=[])
    if L < 1e-6:
        out["note"] = "最後一點已在終點"; LOG.append(out); return
    T0 = np.array(SC.G.webots_tool_slot_transform_world(list(np.radians(last))), float)
    for s in STEPS:
        T = T0.copy(); T[:3, 3] += dv / L * s
        qs = SC.ik_all(T, last)
        if not qs:
            out["steps"].append(dict(step=s, ik=False)); continue
        q = list(map(float, qs[0])); rr = self.check([dict(q=q, finger=fin)])[0]
        out["steps"].append(dict(step=s, ik=True, max_joint_diff_deg=float(np.max(np.abs(np.array(q) - np.array(last)))),
                                 valid=rr["valid"], contacts=rr["contacts"][:10]))
        if not rr["valid"]:
            break
    LOG.append(out)


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "faithful_v5_round_down":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path or sys.path)
        orig = spec.loader.exec_module

        def exec_module(m):
            orig(m)
            base = m.DownMixin.rpc

            def rpc(self, **d):
                STAT["n_rpc"] += 1
                r = base(self, **d)
                if d.get("cmd") == "cartesian" and float(d["start"].get("finger", 0.0)) > 0.0:
                    STAT["n_cart_finger"] += 1
                    if not r.get("ok"):
                        diag(self, d, r)
                return r
            if "rpc" in m.ServerHull.__dict__:
                raise RuntimeError("ServerHull 已自訂 rpc，掛鉤假設不成立")
            m.ServerHull.rpc = rpc; STAT["patched"] = True
        spec.loader.exec_module = exec_module
        return spec


SCRIPT = str(Path(__file__).resolve())


def _dump(out=OUT, script=SCRIPT, entry=str(ENTRY), stat=STAT, log=LOG, js=json):   # 值先綁定：runpy 換掉 __main__ 後模組全域可能已清空
    out.write_text(js.dumps(dict(script=script, entry=entry, stat=stat, diag=log), ensure_ascii=False, indent=1))


sys.meta_path.insert(0, _Hook())
atexit.register(_dump)
runpy.run_path(str(ENTRY), run_name="__main__")
