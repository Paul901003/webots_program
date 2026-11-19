#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_formal_diagretreat.py — 診斷用 oracle（使用者 2026-11-19「照順序做」項目 C）。★ 新檔；grasp_oracle_formal.py 與 official 不動。
＝grasp_oracle_formal（規則、碰撞、IK、判定一行不改），唯一差別：place_round 在「放開後往上退（cartesian_retreat）失敗」時，
  於呼叫 hold() 之前多做診斷並附在該 attempt 的 "retreat_diag"：
    退回路徑＝TCP 從放置點 g2 沿 −u 退到預備點 g2 − d·u（同 place_round 第 247–273 行的 d、u、k）。
    對 s ∈ {0, 0.01, …, d}：q＝C.ik_all(S1.tcp_frame(g2 − s·u, u, k), q_low)（同原規則的 IK 與種子）→ 無解記 no_ik；
    有解取 qs[0]，S.check([{q, finger 0}])（line 模式，與 cartesian 同一份物體尺寸）→ valid、contacts（前 8 筆）。
    另記 MoveIt 回傳的部分路徑最後一點 q_last 的 check 結果。
  診斷只讀不寫：不改場景、不改 ACM、不改回傳的 ok／gate／stage。
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_formal as GF                                  # noqa: E402  (路由場景圖＋import official)
OFF = GF.OFF
G17, F, C, S1, OB = OFF.G17, OFF.F, OFF.C, OFF.S1, OFF.OB


def retreat_diag(S, g2, u, k, d, q_low, up):
    out = dict(d=float(d), q_low=[float(x) for x in q_low], fraction=up.get("fraction"), steps=[])
    if up.get("points"):
        ql = up["points"][-1]; r = S.check([dict(q=ql, finger=0.0)])[0]
        out["q_last"] = dict(q=[float(x) for x in ql], valid=r["valid"], contacts=r["contacts"][:8])
    for s in np.round(np.arange(0.0, d + 1e-9, 0.01), 4):
        qs = C.ik_all(S1.tcp_frame(g2 - s * u, u, k), q_low)
        if not qs:
            out["steps"].append(dict(s=float(s), ik=False)); continue
        r = S.check([dict(q=qs[0], finger=0.0)])[0]
        out["steps"].append(dict(s=float(s), ik=True, q=[float(x) for x in qs[0]], valid=r["valid"], contacts=r["contacts"][:8]))
    return out


def place_round_diag(S, x, present, meshes, objs_all, q0, grip, dd):
    """OFF.place_round 逐行複本，只在 cartesian_retreat 失敗處加 retreat_diag。"""
    oid = f"O{x}"
    g = np.array(grip["grasp_point"])
    u, k, fc = np.array(grip["u"]), np.array(grip["k"]), grip["close_finger"]
    dd = np.asarray(dd, float); g2 = g + dd
    T = dict(plan_joint=[], cartesian=[]); t_start = time.perf_counter(); attempts = []
    _rpc = G17._rpc

    def hold():
        G17.setup(S, present, objs_all); S.attach(oid, grip["q_grasp"], fc); S.acm()

    try:
        hold()
        p_g, R_g = G17._pose(S, grip["q_grasp"], fc)
        p_t = p_g + dd
        qs = [qr for qr in (G17.refine_moveit(S, q, fc, p_t, R_g) for q in C.ik_all(S1.tcp_frame(g2, u, k), q0)) if qr is not None]
        if not qs:
            return dict(ok=False, gate="no_ik", attempts=attempts, dd=dd.tolist())
        T0w = np.eye(4); T0w[:3, :3] = R_g; T0w[:3, 3] = p_t + C.BASE
        t0_ = time.perf_counter(); d, by = OFF.d_place(S, x, T0w, u, fc, present, dd)
        info = dict(prep_d=d, prep_by=by, t_prep_d=round(time.perf_counter() - t0_, 4))
        p2_t = p_t - d * u                                               # noqa: F841（原版即未使用，照抄）
        for q_pl in qs:
            r = S.check([dict(q=q_pl, finger=fc)])[0]
            if not r["valid"]:
                o = G17._objs_in(r["contacts"], oid)
                attempts.append(dict(gate="collision", objs=[b for b in o if b != "target"] or ["robot"], held_contact="target" in o,
                                     contacts=r["contacts"][:6], **info)); continue
            qp = C.ik_all(S1.tcp_frame(g2 - d * u, u, k), q_pl)
            if not qp:
                attempts.append(dict(gate="no_path", stage="prep_no_ik", **info)); continue
            q_pp = qp[0]
            pj = _rpc(S, T, "plan_joint", cmd="plan_joint", start=dict(q=q0, finger=fc), goal_deg=q_pp,
                      planning_time=G17.PLAN_TIME, attempts=G17.PLAN_ATTEMPTS)
            if not pj["ok"]:
                attempts.append(dict(gate="no_path", stage="rrt_to_prep", error_code=pj["error_code"], precheck=pj.get("precheck"),
                                     contacts=pj.get("contacts"), **info)); continue
            t0 = S.fk(q_pp, fc, ["tool0"])["tool0"]
            t_g = list(p_t) + list(S.fk(q_pl, fc, ["tool0"])["tool0"][3:])
            dn = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=q_pp, finger=fc), link="tool0", waypoints=[t_g], eef_step=0.01)
            if not dn["ok"]:
                attempts.append(dict(gate="no_path", stage="cartesian_lower", fraction=dn["fraction"], **info)); continue
            q_low = dn["points"][-1]
            opens = [float(f) for f in np.arange(fc - G17.CLOSE_STEP, 0.0, -G17.CLOSE_STEP)] + [0.0]
            S.acm([(l, oid) for l in F.GRIPPER_LINKS])
            ro = S.check([dict(q=q_low, finger=f) for f in opens])
            S.acm()
            bad = [i for i, v in enumerate(ro) if not v["valid"]]
            if bad:
                attempts.append(dict(gate="no_path", stage="opening", finger=opens[bad[0]], objs=G17._objs_in(ro[bad[0]]["contacts"], oid),
                                     contacts=ro[bad[0]]["contacts"][:6], **info)); continue
            S.detach(oid, q_low, 0.0)
            w = np.array(S.get_world()[oid]) + C.BASE
            err = float(np.max(np.linalg.norm(w - (meshes[x].vertices + dd), axis=1)))
            up = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=q_low, finger=0.0), link="tool0", waypoints=[t0], eef_step=0.01)
            if not up["ok"]:
                diag = retreat_diag(S, g2, u, k, d, q_low, up)          # ★ 唯一新增：在 hold() 之前、場景仍是「已放好」狀態
                attempts.append(dict(gate="no_path", stage="cartesian_retreat", fraction=up["fraction"], retreat_diag=diag, **info))
                hold(); continue
            return dict(ok=True, gate="ok", dd=dd.tolist(), q_place=q_low, q_end=up["points"][-1], placed_err=err, attempts=attempts, **info,
                        traj=[dict(kind="rrt", finger=fc, attached=oid, **G17.seg(pj)), dict(kind="cartesian", finger=fc, attached=oid, **G17.seg(dn)),
                              dict(kind="gripper", finger_from=fc, finger_to=0.0), dict(kind="cartesian", finger=0.0, **G17.seg(up))],
                        t_total=round(time.perf_counter() - t_start, 3))
        return dict(ok=False, gate="failed", attempts=attempts, dd=dd.tolist(), t_total=round(time.perf_counter() - t_start, 3))
    finally:
        S.clear()


if OB._place0 is not OFF.place_round:
    raise RuntimeError("OB._place0 不是 official 的 place_round")
OB._place0 = place_round_diag

if __name__ == "__main__":
    sys.stdin = OFF._Stdin(sys.stdin)
    OFF.O17c.main()
