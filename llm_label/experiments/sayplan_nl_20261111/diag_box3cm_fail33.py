#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_box3cm_fail33.py — 診斷 recheck_qwen_box3cm_prep_v2.json 的 33 題失敗（使用者 2026-11-14「好」）。規則不改。
⚠ 題目設計不夠嚴謹，暫時驗證。
做法：每題取 oracle_log 最後一筆（失敗的那次請求，含完整 scene/target/present/moved/on/q/grip/dest），
  用同一個 oracle（exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_box3.py 的 grasp_oracle_g17c.main 分派）在行程內重播，
  每題重播前 reset（同 recheck）。攔截：
  plan_joint 失敗：在 RRT 模式（全放大＋TABLE_PAD）檢查起點、終點 → valid＋碰撞對。
  cartesian 失敗：停下點 q_stop（points[-1]）的 tool0 位姿沿 waypoint 方向再走 eef_step（0.01 m，同請求）→ 解析 IK（C.ik_all，種子 q_stop，取最近解）
    → 在直線模式（ctx 原尺寸、其餘放大）檢查 → valid＋碰撞對；IK 無解記 no_ik。
  path_f 的 prep_no_ik 且 prep_d > 0.10：同一 q_g 種子改用 0.10 解 IK，記有無解（判斷是否退遠造成）。
  放置姿態碰撞、開爪失敗：碰撞對由 oracle 回傳的 contacts 直接列。
  另：重播結果（graspable/ok）須與原紀錄一致，不一致照列（RRT 隨機）。
輸出：同資料夾 diag_box3cm_fail33.json（已存在則 raise）；stdout 每題摘要。
前置：ROS_DOMAIN_ID=59 move_group（同 recheck）。
"""
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXEC = HERE.parents[1] / "exec"
SRC = HERE / "recheck_qwen_box3cm_prep_v2.json"
OUT = HERE / "diag_box3cm_fail33.json"
if OUT.exists():
    raise RuntimeError(f"{OUT} 已存在")
ROWS = [r for r in json.loads(SRC.read_text())["rows"] if not r["correct"]]
if len(ROWS) != 33:
    raise RuntimeError(f"失敗題數 {len(ROWS)} != 33")
os.environ["ORACLE_PRELOAD"] = ",".join(sorted({r["scene"] for r in ROWS}))
sys.path.insert(0, str(EXEC))
import grasp_oracle_g17h_lazy_mm2_sgw_fast_box3 as OB3  # noqa: E402
import faithful_v4_box as F4                            # noqa: E402
import grasp_g17 as G17                                 # noqa: E402
import grasp_g17f as Ff                                 # noqa: E402
import grasp_oracle_g17c as O17c                        # noqa: E402
import stage1_poses_ik as S1                            # noqa: E402
import stage1c_moveit as C                              # noqa: E402

EV = []                                                 # 目前這題的事件


def pairs(cs):
    return sorted({tuple(sorted(c[:2])) for c in cs})


def chk(S, mode, states):
    S.ensure(mode)
    return F4._V2.rpc(S, cmd="check", states=states)["results"]


_rpc0 = F4.Server.rpc


def rpc(self, **d):
    r = _rpc0(self, **d)
    if d.get("cmd") == "plan_joint" and not r["ok"]:
        f = d["start"]["finger"]
        a, b = chk(self, "rrt", [dict(q=d["start"]["q"], finger=f), dict(q=d["goal_deg"], finger=f)])
        EV.append(dict(kind="rrt_fail", ctx=sorted(self.ctx), start_valid=a["valid"], start_pairs=pairs(a["contacts"]),
                       goal_valid=b["valid"], goal_pairs=pairs(b["contacts"]), tries=r.get("tries")))
    elif d.get("cmd") == "cartesian" and not r["ok"]:
        f = d["start"]["finger"]; q_stop = r["points"][-1] if r["points"] else d["start"]["q"]
        t0 = np.array(self.fk(q_stop, f, ["tool0"])["tool0"]); t0[:3] += C.BASE
        T0 = G17._mat(t0); w = np.array(d["waypoints"][-1][:3]) + C.BASE
        dv = w - T0[:3, 3]; L = float(np.linalg.norm(dv))
        T1 = T0.copy(); T1[:3, 3] += dv / L * min(float(d.get("eef_step", 0.01)), L)
        Ts = T1 @ np.linalg.inv(OB3._ST["Gr"].X)                  # tool0 → toolSlot（IK 用）
        sols = C.ik_all(Ts, q_stop)
        ev = dict(kind="cart_fail", ctx=sorted(self.ctx), fraction=r["fraction"], remain_m=L)
        if not sols:
            ev.update(next_ik=False)
        else:
            q1 = min(sols, key=lambda q: float(np.max(np.abs(np.array(q) - np.array(q_stop)))))
            a, b = chk(self, "line", [dict(q=q_stop, finger=f), dict(q=q1, finger=f)])
            ev.update(next_ik=True, jump_deg=float(np.max(np.abs(np.array(q1) - np.array(q_stop)))), stop_valid=a["valid"],
                      stop_pairs=pairs(a["contacts"]), next_valid=b["valid"], next_pairs=pairs(b["contacts"]))
        EV.append(ev)
    return r


F4.Server.rpc = rpc
_pf = Ff.path_f


def path_f_d(S, x, oid, g, p_pre, u, k, e, q_g, q0, fc, supports, objs_all, T):
    ok, rec = _pf(S, x, oid, g, p_pre, u, k, e, q_g, q0, fc, supports, objs_all, T)
    if rec.get("stage") == "prep_no_ik":
        ik10 = bool(C.ik_all(S1.tcp_frame(g - 0.10 * u, u, k), q_g)) if rec["prep_d"] > 0.10 + 1e-12 else None
        EV.append(dict(kind="prep_no_ik", prep_d=rec["prep_d"], cos_theta=rec["cos_theta"], ik_at_10cm=ik10))
    return ok, rec


Ff.path_f = path_f_d


def lines():
    for R in ROWS:
        yield json.dumps(dict(cmd="reset")) + "\n"
        e = R["oracle_log"][-1]
        yield json.dumps({k: e[k] for k in ("cmd", "scene", "target", "present", "moved", "on", "q", "grip", "dest") if k in e}) + "\n"


class Tap(io.TextIOBase):                               # 接住 main 的 stdout：每題回應時收集該題事件
    def __init__(self):
        self.buf, self.out, self.k = "", [], 0

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            ln, self.buf = self.buf.split("\n", 1)
            if not ln.strip() or ln.strip() == "READY":
                continue
            r = json.loads(ln)
            if "removed" in r:
                EV.clear(); continue
            self.out.append((r, list(EV))); EV.clear()
        return len(s)


def main():
    tap = Tap(); real = sys.stdout
    sys.stdin = OB3._Stdin(lines()); sys.stdout = tap
    try:
        O17c.main()
    finally:
        sys.stdout = real
    if len(tap.out) != len(ROWS):
        raise RuntimeError(f"回應數 {len(tap.out)} != {len(ROWS)}")
    res = []
    for R, (r, ev) in zip(ROWS, tap.out):
        e = R["oracle_log"][-1]
        if "error" in r:
            raise RuntimeError(f"{R['scene']}#{R['task_index']}：{r['error']}")
        now = r.get("graspable", r.get("ok")); was = e.get("graspable", e.get("ok"))
        res.append(dict(scene=R["scene"], task_index=R["task_index"], cmd=e["cmd"], target=e["target"], dest=e.get("dest"),
                        replay_same=now == was, replay_ok=now, events=ev,
                        place_contacts=[pairs(a["contacts"]) for a in r.get("attempts", []) if a.get("contacts")]))
        c = Counter(ev_["kind"] for ev_ in ev)
        print(f"{R['scene']}#{R['task_index']} {e['cmd']} O{e['target']} 重播一致={now == was} 事件={dict(c)}", flush=True)
    OUT.write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, src=SRC.name, n=len(res),
                                                   oracle="exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_box3.py",
                                                   note="題目設計不夠嚴謹，暫時驗證"), rows=res), ensure_ascii=False))


if __name__ == "__main__":
    main()
