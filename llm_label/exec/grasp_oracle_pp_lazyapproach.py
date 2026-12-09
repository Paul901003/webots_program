#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_lazyapproach.py — P-P oracle：夾取姿態＝grasp_lazy_approach；合爪後各段用兩個角度檢查
（規格 llm_label/experiments/task_design_20261115/SPEC_grasp_lazy_approach.md §3，使用者 2026-11-20「好」）。★ 新檔，round_official 不改。

＝grasp_oracle_pp.py（P-P 場景圖＋體素外表面網格、official 鏈），再換三處：
  OB._grasp0 ← grasp_lazy_approach.grasp_lazy_approach
  Ff.path_f  ← path_f2（round_official.path_f_round 複本）
  OB._place0 ← place2（round_official.place_round 複本）
兩個角度：q_c＝chosen["close_finger"]（兩指墊碰到 hull 的較張開角，側面最寬）、FMAX＝0.7（前伸最遠）。合爪後到放開前：
  預備點距離（夾取②／放置）：合爪手指 q_c 與 0.7 兩項一起進 solve_d。
  抬起、直線下放：cartesian 在 q_c、0.7 各跑一次，都要 ok；兩次關節點差 > 1e-6° raise（手指不影響手臂 IK，應相同）。
  放置姿勢 check：q_c、0.7 都要 valid。
  搬運 RRT：用 q_c 規劃；整條路徑在 0.7 重檢——相鄰點線性內插到關節角變化加總 ≤ LLM_LVSF×22π（＝move_group 檢查間隔；
    22π＝本 URDF 關節範圍加總 69.115 rad，見 planning_camfix_nodup_validate_lvsf_totg_launch.py），RRT 場景（全部 3 cm＋TABLE_PAD）、同一 ACM。
  張開：0.7→0 逐格（張開是動作，實際從 q_實際≤0.7 張到 0）。
  夾取點 check（只記錄）：0、q_c、0.7−0.002。attach 用 q_c（附著在 tool0，與手指角無關）。
其餘（IK、RRT 到預備點①、下探、detach、退回、ctx、3 cm 規則、home_check、reset）同 round_official。
除錯輸出 GRASP_LOG＝目錄 → 每次 place 一個 json（attempts，不含軌跡）。
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp as PP                                      # noqa: E402  (P-P 場景＋official 鏈)
import grasp_oracle_g17h_lazy_mm2_sgw_fast_box as OB              # noqa: E402
import grasp_lazy_approach as GLA                                 # noqa: E402

OFF = PP.OFF
F, F4, G17, Ff, PD, B = OFF.F, OFF.F4, OFF.G17, OFF.Ff, OFF.PD, OFF.B
C, S1 = OFF.C, OFF.S1
FMAX = F.FINGER_MAX
LVSF = float(os.environ["LLM_LVSF"])                               # run_with_move_group.sh 匯出；沒有就 KeyError（不可默默用別的值）
SEG = LVSF * 22 * math.pi                                          # 關節角變化加總上限（rad）
if OFF._grasp_b is not OB.grasp_box or Ff.path_f is not OFF.path_f_round or OB._place0 is not OFF.place_round:
    raise RuntimeError("official 鏈與預期不同")


def _same_path(a, b):
    A, Bm = np.asarray(a["points"], float), np.asarray(b["points"], float)
    if A.shape != Bm.shape or (len(A) and np.max(np.abs(A - Bm)) > 1e-6):
        raise RuntimeError(f"q_c 與 0.7 的 cartesian 關節點不同：{A.shape} vs {Bm.shape}")


def _cart2(S, T, start_q, fc, waypoints):
    """cartesian 在 fc、FMAX 各一次；回 (第一次結果, 第二次結果或 None)。"""
    r1 = G17._rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=start_q, finger=fc), link="tool0", waypoints=waypoints, eef_step=0.01)
    if not r1["ok"]:
        return r1, None
    r2 = G17._rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=start_q, finger=FMAX), link="tool0", waypoints=waypoints, eef_step=0.01)
    if r2["ok"]:
        _same_path(r1, r2)
    return r1, r2


def _densify(points_deg):
    P = np.radians(np.asarray(points_deg, float)); out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(math.ceil(float(np.abs(b - a).sum()) / SEG)))
        out += [a + (b - a) * t for t in np.arange(1, n + 1) / n]
    return np.degrees(np.array(out))


def _recheck_rrt(S, points_deg, f):
    """RRT 場景重檢整條路徑（同 OFF.home_check 的方式：ensure('rrt') 後直接送 check）。回 (第一個 invalid 的 index, 結果) 或 None。"""
    Q = _densify(points_deg)
    S.ensure("rrt")
    res = F4._V2.rpc(S, cmd="check", states=[dict(q=list(map(float, q)), finger=float(f)) for q in Q])["results"]
    S.n_checks += len(Q)
    bad = [i for i, r in enumerate(res) if not r["valid"]]
    return (bad[0], res[bad[0]], len(Q)) if bad else (None, None, len(Q))


# ── 預備點距離 ──
def d_pick2(S, x, g, u, k, fc, present):
    oid = f"O{x}"
    T0 = S1.tcp_frame(g, u, k) @ OFF._ST["Gr"].X
    allb = [(f"O{z}", OFF.box_w(S, f"O{z}")) for z in present]
    oth = [(l, b) for l, b in allb if l != oid]
    held = PD.body_from_box(*OFF.box_w(S, oid))
    return OFF.solve_d([("hand_static", OFF.hand_body(T0, 0.0, OFF.STAT), allb), ("hand_open", OFF.hand_body(T0, 0.0, OFF.MOVE), allb),
                        ("hand_closed_qc", OFF.hand_body(T0, fc, OFF.MOVE), oth), ("hand_closed_max", OFF.hand_body(T0, FMAX, OFF.MOVE), oth),
                        ("held", held, oth)], -np.asarray(u, float))


def d_place2(S, x, T0, u, fc, present, dd):
    oid = f"O{x}"
    oth = [(f"O{z}", OFF.box_w(S, f"O{z}")) for z in present if z != x]
    hb = OFF.box_w(S, oid, dd)
    return OFF.solve_d([("hand_static", OFF.hand_body(T0, 0.0, OFF.STAT), oth + [("placed", hb)]),
                        ("hand_closed_qc", OFF.hand_body(T0, fc, OFF.MOVE), oth), ("hand_closed_max", OFF.hand_body(T0, FMAX, OFF.MOVE), oth),
                        ("held", PD.body_from_box(*hb), oth),
                        ("hand_open", OFF.hand_body(T0, 0.0, OFF.MOVE), oth + [("placed", hb)])], -np.asarray(u, float))


# ── 夾取路徑（path_f_round 複本，§3 #3 #6 #7 #8） ──
def path_f2(S, x, oid, g, p_pre, u, k, e, q_g, q0, fc, supports, objs_all, T):
    if not np.allclose(p_pre, g - B.APPROACH_D * u, atol=1e-12):
        raise RuntimeError("p_pre 不是原規則 g − APPROACH_D·u")
    if not (0.0 < fc <= FMAX):
        raise RuntimeError(f"q_c 超出範圍：{fc}")
    key = (tuple(np.round(g, 12)), tuple(np.round(u, 12)), tuple(np.round(k, 12)), round(float(fc), 12))
    if key not in S._dmemo:
        t0_ = time.perf_counter(); present = sorted(int(o[1:]) for o in S.world if o.startswith("O"))
        S._dmemo[key] = (*d_pick2(S, x, g, u, k, fc, present), round(time.perf_counter() - t0_, 4))
    d, by, tdd = S._dmemo[key]
    info = dict(prep_d=d, prep_by=by, t_prep_d=tdd)
    if d is None:
        return False, dict(gate="no_path", stage="prep_no_d", **info)
    _rpc = G17._rpc
    p2 = g - d * u
    qp = C.ik_all(S1.tcp_frame(p2, u, k), q_g)
    if not qp:
        return False, dict(gate="no_path", stage="prep_no_ik", **info)
    q_prep = qp[0]
    pj = _rpc(S, T, "plan_joint", cmd="plan_joint", start=dict(q=q0, finger=0.0), goal_deg=q_prep,
              planning_time=G17.PLAN_TIME, attempts=G17.PLAN_ATTEMPTS)
    if not pj["ok"]:
        return False, dict(gate="no_path", stage="rrt_to_prep", error_code=pj["error_code"], precheck=pj.get("precheck"),
                           contacts=pj.get("contacts"), **info)
    t0 = S.fk(q_prep, 0.0, ["tool0"])["tool0"]
    t_g = list(np.array(t0[:3]) + (g - p2)) + list(t0[3:])
    dn = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=q_prep, finger=0.0), link="tool0", waypoints=[t_g], eef_step=0.01)
    if not dn["ok"]:
        return False, dict(gate="no_path", stage="cartesian_descend", fraction=dn["fraction"], **info)
    q_end = dn["points"][-1]
    depth_fk = G17.pad_depth(S, q_end, fc, e, u)
    S.acm()
    fs_chk = (0.0, fc, FMAX - 2e-3)
    mv = S.check([dict(q=q_end, finger=f_) for f_ in fs_chk])
    moveit_check = [dict(finger=f_, valid=r_["valid"], contacts=r_["contacts"][:6]) for f_, r_ in zip(fs_chk, mv)]
    S.attach(oid, q_end, fc)
    try:
        S.acm([(oid, "table_link")] + [(oid, f"O{z}") for z in supports])
        up, up2 = _cart2(S, T, q_end, fc, [t0])
    finally:
        S.acm(); S.detach(oid, q_end, fc); S.scene([objs_all[x]], [oid])
    if not up["ok"]:
        return False, dict(gate="no_path", stage="cartesian_lift", fraction=up["fraction"], **info)
    if not up2["ok"]:
        return False, dict(gate="no_path", stage="cartesian_lift_max", fraction=up2["fraction"], **info)
    S._last_prep = (p2.tolist(), d, by)
    return True, dict(gate="ok", q_prep=q_prep, q_grasp=q_end, depth_fk=depth_fk, q_end=up["points"][-1], moveit_check=moveit_check, **info,
                      traj=[dict(kind="rrt", finger=0.0, **G17.seg(pj)), dict(kind="cartesian", finger=0.0, **G17.seg(dn)),
                            dict(kind="gripper", finger_from=0.0, finger_to=fc),
                            dict(kind="cartesian", finger=fc, attached=oid, **G17.seg(up))])


# ── 放置（place_round 複本，§3 #10–#14） ──
def place2(S, x, present, meshes, objs_all, q0, grip, dd):
    oid = f"O{x}"
    g = np.array(grip["grasp_point"])
    u, k, fc = np.array(grip["u"]), np.array(grip["k"]), grip["close_finger"]
    if not (0.0 < fc <= FMAX):                       # grip 只帶 plan_check_g17.py:96 的六個欄位（無 close_finger_max）；最深一律 FMAX
        raise RuntimeError(f"grip 角度不符：{grip['close_finger']}")
    dd = np.asarray(dd, float); g2 = g + dd
    T = dict(plan_joint=[], cartesian=[]); t_start = time.perf_counter(); attempts = []
    _rpc = G17._rpc

    def hold():
        G17.setup(S, present, objs_all); S.attach(oid, grip["q_grasp"], fc); S.acm()

    def fin(r):
        if os.environ.get("GRASP_LOG"):
            Path(os.environ["GRASP_LOG"], f"place_O{x}_{int(time.time() * 1000)}.json").write_text(
                json.dumps(GLA._js(dict(r, x=x, present=present)), ensure_ascii=False))
        return r

    try:
        hold()
        p_g, R_g = G17._pose(S, grip["q_grasp"], fc)
        p_t = p_g + dd
        qs = [qr for qr in (G17.refine_moveit(S, q, fc, p_t, R_g) for q in C.ik_all(S1.tcp_frame(g2, u, k), q0)) if qr is not None]
        if not qs:
            return fin(dict(ok=False, gate="no_ik", attempts=attempts, dd=dd.tolist()))
        T0w = np.eye(4); T0w[:3, :3] = R_g; T0w[:3, 3] = p_t + C.BASE
        t0_ = time.perf_counter(); d, by = d_place2(S, x, T0w, u, fc, present, dd)
        info = dict(prep_d=d, prep_by=by, t_prep_d=round(time.perf_counter() - t0_, 4))
        if d is None:
            attempts.append(dict(gate="no_path", stage="prep_no_d", **info))
            return fin(dict(ok=False, gate="failed", attempts=attempts, dd=dd.tolist(), t_total=round(time.perf_counter() - t_start, 3)))
        for q_pl in qs:
            rr = S.check([dict(q=q_pl, finger=fc), dict(q=q_pl, finger=FMAX)])
            bad = [r for r in rr if not r["valid"]]
            if bad:
                o = G17._objs_in(bad[0]["contacts"], oid)
                attempts.append(dict(gate="collision", objs=[b for b in o if b != "target"] or ["robot"], held_contact="target" in o,
                                     finger=[fc, FMAX][rr.index(bad[0])], contacts=bad[0]["contacts"][:6], **info)); continue
            qp = C.ik_all(S1.tcp_frame(g2 - d * u, u, k), q_pl)
            if not qp:
                attempts.append(dict(gate="no_path", stage="prep_no_ik", **info)); continue
            q_pp = qp[0]
            pj = _rpc(S, T, "plan_joint", cmd="plan_joint", start=dict(q=q0, finger=fc), goal_deg=q_pp,
                      planning_time=G17.PLAN_TIME, attempts=G17.PLAN_ATTEMPTS)
            if not pj["ok"]:
                attempts.append(dict(gate="no_path", stage="rrt_to_prep", error_code=pj["error_code"], precheck=pj.get("precheck"),
                                     contacts=pj.get("contacts"), **info)); continue
            ib, rb, nq = _recheck_rrt(S, pj["points"], FMAX)
            if ib is not None:
                attempts.append(dict(gate="no_path", stage="rrt_to_prep_recheck", index=ib, n_states=nq,
                                     objs=G17._objs_in(rb["contacts"], oid), contacts=rb["contacts"][:6], **info)); continue
            t0 = S.fk(q_pp, fc, ["tool0"])["tool0"]
            t_g = list(p_t) + list(S.fk(q_pl, fc, ["tool0"])["tool0"][3:])
            dn, dn2 = _cart2(S, T, q_pp, fc, [t_g])
            if not dn["ok"]:
                attempts.append(dict(gate="no_path", stage="cartesian_lower", fraction=dn["fraction"], **info)); continue
            if not dn2["ok"]:
                attempts.append(dict(gate="no_path", stage="cartesian_lower_max", fraction=dn2["fraction"], **info)); continue
            q_low = dn["points"][-1]
            opens = [float(f) for f in np.arange(FMAX - G17.CLOSE_STEP, 0.0, -G17.CLOSE_STEP)] + [0.0]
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
                attempts.append(dict(gate="no_path", stage="cartesian_retreat", fraction=up["fraction"], **info))
                hold(); continue
            return fin(dict(ok=True, gate="ok", dd=dd.tolist(), q_place=q_low, q_end=up["points"][-1], placed_err=err, attempts=attempts, **info,
                            traj=[dict(kind="rrt", finger=fc, attached=oid, **G17.seg(pj)), dict(kind="cartesian", finger=fc, attached=oid, **G17.seg(dn)),
                                  dict(kind="gripper", finger_from=fc, finger_to=0.0), dict(kind="cartesian", finger=0.0, **G17.seg(up))],
                            t_total=round(time.perf_counter() - t_start, 3)))
        return fin(dict(ok=False, gate="failed", attempts=attempts, dd=dd.tolist(), t_total=round(time.perf_counter() - t_start, 3)))
    finally:
        S.clear()


OB._grasp0, Ff.path_f, OB._place0 = GLA.grasp_lazy_approach, path_f2, place2
if OB._grasp0 is not GLA.grasp_lazy_approach or Ff.path_f is not path_f2 or OB._place0 is not place2:
    raise RuntimeError("替換失敗")

if __name__ == "__main__":
    sys.stdin = OFF._Stdin(sys.stdin)
    OFF.O17c.main()
