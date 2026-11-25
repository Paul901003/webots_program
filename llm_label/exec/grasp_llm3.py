#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_llm3.py — pick(X) 的幾何檢查，關卡順序照 LLM³（Wang et al., IROS 2024, arXiv 2403.11552；程式 AssassinWS/LLM-TAMP
envs/pb_env.motion_planning：① IK → ② 終點姿態碰撞 → ③ 路徑規劃），夾取姿態用我們的實際夾取（非 LLM³ 的「物體上方 5 cm + 瞬移附著」）。

使用者 2026-10-27 確認（g5 規格）：
  候選 = grasp_gen.candidates（OBB 兩軸 × θ 90/75/60/45 × h±）；入射點對目標凸包打射線；指墊最低點 ≥ max(桌面, 支撐物頂) + TABLE_CLEAR。
  每個候選依序過關，第一個全部通過者 = 可夾：
    ⓪ too_wide：該軸寬 > MAX_W 0.12（候選被 grasp_gen 略過）
       no_grasp_height：找不到「指墊離桌/支撐物 ≥ 5 mm 且與物體重疊 ≥ 1 cm」的高度（= grasp_gen 的 table_clearance_unreachable；
         ref = table / support，support 表示有支撐物墊高下限或合爪碰支撐物上抬到極限）
    ① no_ik：夾取姿態（終點）沒有 IK 解（ik_all 多種子）
    ② collision：終點姿態（夾爪全開、目標在場）夾爪/手臂任何連桿與「目標以外物體或桌面」碰撞；objs 記錄碰到的 O 編號 / table。
       終點姿態碰到目標本身記 collision_target。
    ③ no_path：RRTConnect（/plan_kinematic_path，HOME→預備點，planning_time 10 s、attempts 10）失敗、預備點無 IK，
       或笛卡兒下探（預備點→夾取點，夾爪全開、不可碰任何物體含目標）fraction < 1，或合爪過程碰到目標以外物體，
       或目標附著後笛卡兒抬起（夾取點→預備點）fraction < 1。stage 欄記錄是哪一段。
    合爪過程（每 0.05 rad，只允許夾爪↔目標）碰到桌面或支撐物 → 夾取點上抬 D_STEP 5 mm 重做該候選（同 grasp_gen_v3）。
  拿掉 grasp_gen_v3 的「相機不能朝下」規則（MTC/LLM³ 皆無；相機碰撞由 MoveIt 檢查）。
  合爪不交給 MoveIt 規劃：SRDF 只有 ur5e_arm 群組（無夾爪群組），改以每 0.05 rad 碰撞檢查（與關節插值等效）。
回傳每個候選、每個 IK 解的關卡結果（全部記錄）；回饋給 LLM 的篩選在 plan_check_llm3。
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_gen as GG                         # noqa: E402

S1, B, C, D = GG.S1, GG.B, GG.C, GG.D
CLOSE_STEP = 0.05
PLAN_TIME, PLAN_ATTEMPTS = 10.0, 10


def _objs_in(contacts, oid):
    """接觸對中的非機器人物件：O 編號（目標記 'target'）、桌面記 'table'。"""
    out = set()
    for c1, c2, _ in contacts:
        for b in (c1, c2):
            if b == oid:
                out.add("target")
            elif b.startswith("O") and b[1:].isdigit():
                out.add(b)
            elif b == "table_link":
                out.add("table")
    return sorted(out)


def _rpc(S, T, key, **kw):
    t0 = time.perf_counter(); r = S.rpc(**kw); T[key].append(round(time.perf_counter() - t0, 3)); return r


def try_ik(S, x, oid, mesh_x, g, p_pre, u, k, q_g, supports, objs_all, T):
    """單一終點 IK 解的 ② ③；回傳 (ok, 紀錄)。結束時場景恢復為原狀、基準 ACM。"""
    r = S.check([dict(q=q_g, finger=0.0)])[0]
    if not r["valid"]:
        o = _objs_in(r["contacts"], oid)
        others = [b for b in o if b != "target"]
        if others:
            return False, dict(gate="collision", objs=others, contacts=r["contacts"][:6])
        if "target" in o:
            return False, dict(gate="collision_target", contacts=r["contacts"][:6])
        return False, dict(gate="collision", objs=["robot"], contacts=r["contacts"][:6])     # 自碰撞
    qp = C.ik_all(S1.tcp_frame(p_pre, u, k), q_g)
    if not qp:
        return False, dict(gate="no_path", stage="prep_no_ik")
    q_prep = qp[0]
    pj = _rpc(S, T, "plan_joint", cmd="plan_joint", start=dict(q=S1.HOME_DEG, finger=0.0), goal_deg=q_prep,
              planning_time=PLAN_TIME, attempts=PLAN_ATTEMPTS)
    if not pj["ok"]:
        return False, dict(gate="no_path", stage="rrt_home_to_prep", error_code=pj["error_code"])
    t0 = S.fk(q_prep, 0.0, ["tool0"])["tool0"]
    t_g = list(np.array(t0[:3]) + (g - p_pre)) + list(t0[3:])
    dn = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=q_prep, finger=0.0), link="tool0", waypoints=[t_g], eef_step=0.01)
    if not dn["ok"]:
        return False, dict(gate="no_path", stage="cartesian_descend", fraction=dn["fraction"])
    q_end = dn["points"][-1]
    z_lo, z_hi = F.pad_z_range(g, u, k, GG.OPEN_HALF, GG.PAD_BOX)
    width, _ = F.grasp_width(mesh_x, k, z_lo, min(z_hi, float(mesh_x.vertices[:, 2].max())))
    try:
        fc, _ = F.close_angle(S, q_end, width)
    except RuntimeError as e:
        return False, dict(gate="no_grasp_width", err=str(e))
    mids = [float(f) for f in np.arange(CLOSE_STEP, fc, CLOSE_STEP)] + [fc]
    S.acm([(l, oid) for l in F.GRIPPER_LINKS])
    rm = S.check([dict(q=q_end, finger=f) for f in mids])
    S.acm()
    bad = [i for i, v in enumerate(rm) if not v["valid"]]
    if bad:
        o = _objs_in(rm[bad[0]]["contacts"], oid)
        sup = [f"O{z}" for z in supports]
        raise_ = "table" in o or any(b in sup for b in o)
        return False, dict(gate="closing_contact", objs=o, finger=mids[bad[0]], close=fc, raise_=raise_,
                           contacts=rm[bad[0]]["contacts"][:6])
    att = F.attached(S, oid, mesh_x, C.BASE, q_end, fc)
    S.scene([], [oid]); S.acm([(oid, "table_link")] + [(oid, f"O{z}") for z in supports])
    try:
        up = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=q_end, finger=fc, attached=[att]), link="tool0",
                  waypoints=[t0], eef_step=0.01)
    finally:
        S.scene([objs_all[x]], []); S.acm()
    if not up["ok"]:
        return False, dict(gate="no_path", stage="cartesian_lift", fraction=up["fraction"])
    return True, dict(gate="ok", q_prep=q_prep, q_grasp=q_end, close_finger=fc, grasp_width=width,
                      n_points=dict(rrt=len(pj["points"]), descend=len(dn["points"]), lift=len(up["points"])))


def eval_cand(S, x, oid, cand, c, mesh_x, meshes, supports, objs_all, T):
    """一個候選；回傳 dict(ok, gate/結果, attempts=[每個 IK 解或每次上抬的紀錄])。"""
    u, a = cand["u"], cand["a"]
    e = D.entry_point(mesh_x.convex_hull, c, u)
    g0 = e + float(min(GG.PAD_HALF, np.linalg.norm(c - e))) * u
    top = float(mesh_x.vertices[:, 2].max())
    floor = max([0.0] + [float(meshes[z].vertices[:, 2].max()) for z in supports])
    dlt = 0.0
    while GG.pad_min_z(g0 + np.array([0, 0, dlt]), u, a) < floor + GG.TABLE_CLEAR:
        dlt += GG.D_STEP
    attempts, raised_by = [], ("support" if supports else "table")
    while True:
        g = g0 + np.array([0, 0, dlt])
        if GG.pad_min_z(g, u, a) > top - GG.MIN_OVERLAP:
            return dict(ok=False, gate="no_grasp_height", ref=raised_by, delta=dlt, attempts=attempts)
        p_pre = g - B.APPROACH_D * u
        n_ik, retry = 0, False
        for sgn in (1, -1):
            k = sgn * a
            for q_g in C.ik_all(S1.tcp_frame(g, u, k), S1.HOME_DEG):
                n_ik += 1
                ok, rec = try_ik(S, x, oid, mesh_x, g, p_pre, u, k, q_g, supports, objs_all, T)
                rec.update(sign=sgn, delta=round(dlt, 4))
                attempts.append(rec)
                if ok:
                    return dict(ok=True, gate="ok", grasp_point=g.tolist(), prep=p_pre.tolist(), delta=dlt, sign=sgn,
                                attempts=attempts, **{k_: v for k_, v in rec.items() if k_ not in ("sign", "delta", "gate")})
                if rec["gate"] == "closing_contact":
                    if rec["raise_"]:                                  # 碰桌面/支撐物 → 上抬重做（本筆被後續取代）
                        retry = True
                        if "table" not in rec["objs"]:
                            raised_by = "support"
                    else:                                              # 合爪碰目標以外的其他物體 → 規格 ③（stage closing）
                        rec["gate"], rec["stage"] = "no_path", "closing"
        if n_ik == 0:
            return dict(ok=False, gate="no_ik", delta=dlt, attempts=attempts)
        if not retry:
            return dict(ok=False, gate="failed", delta=dlt, attempts=attempts)
        dlt += GG.D_STEP


def summarize(cands_res):
    """pick 層的失敗歸因（全部記錄）：
    cand_outcomes：每個候選的最終結果（too_wide / no_grasp_height_table / no_grasp_height_support / no_ik / failed）次數；
    attempt_gates：failed 候選中各 IK 解停在哪一關（collision / collision_target / no_path:<stage> / no_grasp_width）次數
      （合爪碰桌面/支撐物而上抬重做的那筆被後續取代，不計）；
    collision_objs：終點姿態碰到的物體（O 編號 / table / robot）次數；closing_objs：合爪碰到的目標以外物體次數；
    categories：出現過的類別集合（給回饋篩選用）。"""
    from collections import Counter
    co, ag, cobj, clo = Counter(), Counter(), Counter(), Counter()
    for r in cands_res:
        if r.get("skipped"):
            co["too_wide"] += 1; continue
        co[r["gate"] if r["gate"] != "no_grasp_height" else f"no_grasp_height_{r['ref']}"] += 1
        for a in r.get("attempts", []):
            if a["gate"] == "closing_contact":
                continue
            ag[a["gate"] if a["gate"] != "no_path" else f"no_path:{a['stage']}"] += 1
            if a["gate"] == "collision":
                cobj.update(a["objs"])
            if a["gate"] == "no_path" and a.get("stage") == "closing":
                clo.update(a["objs"])
    cats = {k for k in co if k != "failed"} | {k.split(":")[0] for k in ag}
    return dict(cand_outcomes=dict(co), attempt_gates=dict(ag), collision_objs=dict(cobj), closing_objs=dict(clo),
                categories=sorted(cats))


def grasp(S, x, present, sg, meshes, objs_all):
    """pick(X) 在 present 場景下：回傳 dict(graspable, chosen, candidates, summary, timing)。"""
    oid = f"O{x}"
    w = S.scene([objs_all[i] for i in present], [f"O{i}" for i in range(50)]); S.acm()
    if sorted(int(o[1:]) for o in w if o.startswith("O")) != sorted(present):
        raise RuntimeError(f"world 物體 {w} != present {present}")
    supports = [z for z in present if sg["on"][x][z]]
    c = np.array(sg["nodes"][x]["centroid_m"])
    cands, _ = GG.candidates(meshes[x], c)
    T = dict(plan_joint=[], cartesian=[]); n0 = S.n_checks; t0 = time.perf_counter()
    res, chosen = [], None
    try:
        for cd in cands:
            if "skipped" in cd:
                res.append(dict(axis=cd["axis"], skipped=cd["skipped"], width=cd["width"])); continue
            r = eval_cand(S, x, oid, cd, c, meshes[x], meshes, supports, objs_all, T)
            r.update(axis=cd["axis"], theta=cd["theta"], h_sign=cd["h_sign"])
            res.append(r)
            if r["ok"]:
                chosen = {k_: r[k_] for k_ in ("axis", "theta", "h_sign", "grasp_point", "delta", "sign", "close_finger")}
                break
    finally:
        S.scene([], [f"O{i}" for i in range(50)]); S.acm()
    return dict(graspable=chosen is not None, chosen=chosen, supports=supports, candidates=res,
                summary=None if chosen else summarize(res), n_checks=S.n_checks - n0,
                t_plan_joint=T["plan_joint"], t_cartesian=T["cartesian"], t_total=round(time.perf_counter() - t0, 3))
