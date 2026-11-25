#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_g17e.py — g17e 夾取（使用者 2026-11-09 確認；grasp_g17.py / grasp_g17d.py 不改）。

與 g17 的差別只在「夾爪放哪裡」與「合爪停在哪」：
  1. 夾爪放哪裡：用物體 bbox（xy＝OBB 兩軸 S1.short_axis_xy，z＝網格最低～最高；候選軸 a 本來就是這兩軸，寬度＝bbox 沿 a 的寬）。
     入口點 e＝穿過質心 c、沿接近方向 u 往回打到 bbox 表面的點；L＝同一條線在 bbox 內沿 u 的長度。
     指墊接觸面積 A(s)＝在「過 c、垂直 a」的平面上，合爪後指墊面（沿 u 0.07 × 沿 w=u×a 0.03）與 bbox 截面矩形的重疊面積（shapely）。
       s＝合爪後兩指墊中點沿 u 到 e 的距離（同 g17 的深度定義），合爪角先用 bbox 寬估 fc_bbox（Gripper.fc），Δ(fc_bbox) 由 FK 算。
     深度：A(s) 取最大（容差 1e-3 相對）；其中指墊前緣不超出 bbox 對面（s+0.035 ≤ L）者優先，再取中點最接近質心（|s−|c−e||最小）。
       → 物體夠大（L ≥ 0.07）時指墊整片壓上且中點盡量對質心；物體太小時前緣貼對面（深度因此變淺）。
     上抬：開爪與合爪(fc_bbox)兩種指墊 8 角點最低 z 須 ≥ 支撐物頂面（無則桌面）＋TABLE_CLEAR 5 mm，否則每次上抬 D_STEP 5 mm
       （g17 只看開爪；合爪後指墊沿 u 前移，只看開爪會讓合爪後指墊低於物體底部——2026-11-09 杯子實測）；
       指墊最低 z > 物體頂面 − MIN_OVERLAP 1 cm → no_grasp_height。上抬會減少面積。
     候選順序：每個候選（OBB 兩軸 × θ 90/75/60/45 × h±，寬 > 0.12 m 跳過；同 g17）先算上抬後的 A，由大到小試；同面積照原順序。
  2. 合爪停在哪（使用者選 (1)：篩題用 MoveIt 幾何接觸代替力度感測器，實際 Webots 執行再用力矩回饋）：
     MoveIt 合爪檢查**不再允許夾爪↔目標**；finger 每 CLOSE_STEP 0.05 rad 合一次直到 FINGER_MAX 0.7：
       第一次不合法時：碰到桌面／其他物體 → closing_contact（照 g17 上抬重試）；碰到目標但接觸 link 有指墊以外 → non_pad_contact（此 IK 解失敗）；
       只有指墊碰目標 → 在上一步與這一步間二分到 1e-3 rad，取最後一個不接觸的角度為合爪角 fc（感測器觸發、停下）。
     合到 FINGER_MAX 都沒碰到目標 → no_contact（夾空）。之後 attach（touch_links＝夾爪）、直線抬起，同 g17。
  其餘（IK、終點碰撞、RRT 到預備點、直線下探、attach/抬起、place）與 g17 相同；手臂路徑碰撞全用原始網格。
  記錄：fc_bbox、實際接觸角 fc、接觸 link、bbox 面積 A、合爪後指墊頂端沿 u 超過質心的量（tip_past_centroid；Webots 鏈 FK 近似，差 < 1 mm）。
使用：import 本檔後呼叫 patch()（把 grasp_g17.grasp 換成 grasp_e；oracle 透過 grasp_g17.grasp 呼叫）。
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_g17 as G17                        # noqa: E402

GG, B, C, S1 = G17.GG, G17.B, G17.C, G17.S1
PAD_HALF_U, PAD_HALF_W = 0.035, float(G17.PAD_SIZE[0]) / 2
BISECT_TOL = 1e-3
AREA_RTOL = 1e-3
PADS = {F.PAD_L, F.PAD_R}


class BBox:
    def __init__(self, mesh_x):
        s, _ = S1.short_axis_xy(mesh_x)
        self.ax = np.array([s, [-s[1], s[0], 0.0], [0, 0, 1.0]])
        P = mesh_x.vertices @ self.ax.T
        self.lo, self.hi = P.min(axis=0), P.max(axis=0)

    def ray(self, p, d):
        """直線 p + t·d 在 bbox 內的 t 區間 (tmin, tmax)。"""
        pp, dd = self.ax @ p, self.ax @ d
        t0, t1 = -np.inf, np.inf
        for i in range(3):
            if abs(dd[i]) < 1e-12:
                if not (self.lo[i] - 1e-12 <= pp[i] <= self.hi[i] + 1e-12):
                    return None
                continue
            a, b = (self.lo[i] - pp[i]) / dd[i], (self.hi[i] - pp[i]) / dd[i]
            t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        return (t0, t1) if t0 <= t1 else None

    def section(self, c, a):
        """過 c、垂直 a 的平面上 bbox 截面（a 為 bbox 水平軸之一）：回傳 (h0, 截面 shapely 矩形)；座標＝(·h0, ·z) 相對 c。"""
        from shapely.geometry import box
        i = int(np.argmax(np.abs(self.ax[:2] @ a)))
        j = 1 - i
        h0 = self.ax[j]
        ch, cz = float(c @ h0), float(c[2])
        return h0, box(self.lo[j] - ch, self.lo[2] - cz, self.hi[j] - ch, self.hi[2] - cz)


def pad_poly(u, w, h0, off_u, dz):
    """指墊面在 (h0, z) 平面的多邊形：中心＝c + off_u·u + (0,0,dz)，沿 u ±0.035、沿 w ±0.015。"""
    from shapely.geometry import Polygon
    U = np.array([u @ h0, u[2]]); W = np.array([w @ h0, w[2]])
    m = off_u * U + np.array([0.0, dz])
    return Polygon([m + su * PAD_HALF_U * U + sw * PAD_HALF_W * W for su, sw in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def plan_pose(Gr, bb, mesh_x, cand, c, floor):
    """bbox 規則求 (e, dc, L, s, fc_bbox, Δ, dlt, A, gate)。gate=None 表示通過幾何前置（尚未 MoveIt）。"""
    u, a = np.asarray(cand["u"], float), np.asarray(cand["a"], float)
    r = bb.ray(c, u)
    if r is None or r[0] > 0 or r[1] < 0:
        raise ValueError(f"質心不在 bbox 內（{r}）")
    dc, L = -r[0], r[1] - r[0]
    e = c - dc * u
    w = np.cross(u, a); w /= np.linalg.norm(w)
    h0, rect = bb.section(c, a)
    area = lambda s, dz: pad_poly(u, w, h0, s - dc, dz).intersection(rect).area
    ss = sorted(set(np.round(np.r_[np.arange(-PAD_HALF_U, L + PAD_HALF_U + 1e-9, 5e-4), [L - PAD_HALF_U, PAD_HALF_U, dc]], 9)))
    As = np.array([area(s, 0.0) for s in ss])
    Amax = float(As.max())
    plat = [s for s, A in zip(ss, As) if A >= Amax * (1 - AREA_RTOL)]
    inside = [s for s in plat if s + PAD_HALF_U <= L + 1e-9]
    pool = inside if inside else [min(plat, key=lambda s: s + PAD_HALF_U)]
    s = min(pool, key=lambda s: abs(s - dc))
    fc = Gr.fc(float(cand["width"]))
    Dl = Gr.shift(fc, u, a)
    top = float(mesh_x.vertices[:, 2].max())
    dlt = 0.0
    while True:
        g = e + (s - Dl) * u + np.array([0, 0, dlt])
        zmin = min(float(Gr.corners(g, u, a, 0.0)[:, 2].min()), float(Gr.corners(g, u, a, fc)[:, 2].min()))
        if zmin > top - GG.MIN_OVERLAP:
            return dict(e=e, dc=dc, L=L, s=s, fc_bbox=fc, shift=Dl, delta=dlt, area=0.0, area_max=Amax, gate="no_grasp_height")
        if zmin >= floor + GG.TABLE_CLEAR:
            break
        dlt += GG.D_STEP
    return dict(e=e, dc=dc, L=L, s=s, fc_bbox=fc, shift=Dl, delta=dlt, area=area(s, dlt), area_max=Amax, gate=None, _area=area)


def close_until_contact(S, q_end, oid, supports):
    """MoveIt 幾何接觸代替力度感測器：回傳 (ok, dict)。"""
    steps = [float(f) for f in np.arange(G17.CLOSE_STEP, F.FINGER_MAX, G17.CLOSE_STEP)] + [F.FINGER_MAX]
    S.acm()
    rm = S.check([dict(q=q_end, finger=f) for f in steps])

    def classify(r):
        o = G17._objs_in(r["contacts"], oid)
        others = [b for b in o if b != "target"]
        if others:
            return "other", others
        tl = sorted({(c2 if c1 == oid else c1) for c1, c2, _ in r["contacts"] if oid in (c1, c2)})
        if not tl:
            return "robot", [c[:2] for c in r["contacts"][:6]]
        return ("pad" if set(tl) <= PADS else "non_pad"), tl

    lo = 0.0
    for f, r in zip(steps, rm):
        if r["valid"]:
            lo = f; continue
        kind, info = classify(r)
        if kind == "other":
            raise_ = "table" in info or any(b in {f"O{z}" for z in supports} for b in info)
            return False, dict(gate="closing_contact", objs=info, finger=f, raise_=raise_, contacts=r["contacts"][:6])
        if kind != "pad":
            return False, dict(gate=kind + "_contact", links=info, finger=f, contacts=r["contacts"][:6])
        hi, links = f, info
        while hi - lo > BISECT_TOL:
            m = (lo + hi) / 2
            rr = S.check([dict(q=q_end, finger=m)])[0]
            if rr["valid"]:
                lo = m; continue
            k2, i2 = classify(rr)
            if k2 == "other":
                raise_ = "table" in i2 or any(b in {f"O{z}" for z in supports} for b in i2)
                return False, dict(gate="closing_contact", objs=i2, finger=m, raise_=raise_, contacts=rr["contacts"][:6])
            if k2 != "pad":
                return False, dict(gate=k2 + "_contact", links=i2, finger=m, contacts=rr["contacts"][:6])
            hi, links = m, i2
        return True, dict(fc=lo, contact_finger=hi, contact_links=links)
    return False, dict(gate="no_contact", finger=F.FINGER_MAX)


def try_ik_e(S, x, oid, g, p_pre, u, k, e, q_g, q0, supports, objs_all, T):
    _rpc = G17._rpc
    r = S.check([dict(q=q_g, finger=0.0)])[0]
    if not r["valid"]:
        o = G17._objs_in(r["contacts"], oid); others = [b for b in o if b != "target"]
        if others:
            return False, dict(gate="collision", objs=others, contacts=r["contacts"][:6])
        if "target" in o:
            return False, dict(gate="collision_target", contacts=r["contacts"][:6])
        return False, dict(gate="collision", objs=["robot"], contacts=r["contacts"][:6])
    qp = C.ik_all(S1.tcp_frame(p_pre, u, k), q_g)
    if not qp:
        return False, dict(gate="no_path", stage="prep_no_ik")
    q_prep = qp[0]
    pj = _rpc(S, T, "plan_joint", cmd="plan_joint", start=dict(q=q0, finger=0.0), goal_deg=q_prep,
              planning_time=G17.PLAN_TIME, attempts=G17.PLAN_ATTEMPTS)
    if not pj["ok"]:
        return False, dict(gate="no_path", stage="rrt_to_prep", error_code=pj["error_code"])
    t0 = S.fk(q_prep, 0.0, ["tool0"])["tool0"]
    t_g = list(np.array(t0[:3]) + (g - p_pre)) + list(t0[3:])
    dn = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=q_prep, finger=0.0), link="tool0", waypoints=[t_g], eef_step=0.01)
    if not dn["ok"]:
        return False, dict(gate="no_path", stage="cartesian_descend", fraction=dn["fraction"])
    q_end = dn["points"][-1]
    ok, cl = close_until_contact(S, q_end, oid, supports)
    if not ok:
        return False, cl
    fc = cl["fc"]
    depth_fk = G17.pad_depth(S, q_end, fc, e, u)
    S.attach(oid, q_end, fc)
    try:
        S.acm([(oid, "table_link")] + [(oid, f"O{z}") for z in supports])
        up = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=q_end, finger=fc), link="tool0", waypoints=[t0], eef_step=0.01)
    finally:
        S.acm(); S.detach(oid, q_end, fc); S.scene([objs_all[x]], [oid])
    if not up["ok"]:
        return False, dict(gate="no_path", stage="cartesian_lift", fraction=up["fraction"])
    return True, dict(gate="ok", q_prep=q_prep, q_grasp=q_end, close_finger=fc, contact_finger=cl["contact_finger"],
                      contact_links=cl["contact_links"], depth_fk=depth_fk, q_end=up["points"][-1],
                      traj=[dict(kind="rrt", finger=0.0, **G17.seg(pj)), dict(kind="cartesian", finger=0.0, **G17.seg(dn)),
                            dict(kind="gripper", finger_from=0.0, finger_to=fc),
                            dict(kind="cartesian", finger=fc, attached=oid, **G17.seg(up))])


def eval_cand_e(S, Gr, x, oid, cand, c, P, supports, objs_all, q0, T):
    u, a = np.asarray(cand["u"], float), np.asarray(cand["a"], float)
    e, s, Dl = P["e"], P["s"], P["shift"]
    dlt, attempts = P["delta"], []
    top = P["top"]
    while True:
        g = e + (s - Dl) * u + np.array([0, 0, dlt])
        zmin = min(float(Gr.corners(g, u, a, 0.0)[:, 2].min()), float(Gr.corners(g, u, a, P["fc_bbox"])[:, 2].min()))
        if zmin > top - GG.MIN_OVERLAP:
            return dict(ok=False, gate="no_grasp_height", ref="support" if supports else "table", attempts=attempts)
        p_pre = g - B.APPROACH_D * u
        n_ik, retry = 0, False
        for sgn in (1, -1):
            k = sgn * a
            for q_g in C.ik_all(S1.tcp_frame(g, u, k), q0):
                n_ik += 1
                ok, rec = try_ik_e(S, x, oid, g, p_pre, u, k, e, q_g, q0, supports, objs_all, T)
                rec.update(sign=sgn, delta=round(dlt, 4), depth=round(s, 4))
                attempts.append(rec)
                if ok:
                    tip = float((Gr.corners(g, u, k, rec["close_finger"]) @ u).max() - c @ u)
                    return dict(ok=True, gate="ok", grasp_point=g.tolist(), prep=p_pre.tolist(), entry=e.tolist(), u=u.tolist(), k=k.tolist(),
                                depth=s, depth_centroid=P["dc"], bbox_len_u=P["L"], fc_bbox=P["fc_bbox"], shift=Dl, delta=dlt, sign=sgn,
                                area=P["_area"](s, dlt), area_max=P["area_max"], tip_past_centroid=tip, attempts=attempts,
                                **{k_: v for k_, v in rec.items() if k_ not in ("sign", "delta", "gate", "depth")})
                if rec["gate"] == "closing_contact" and rec["raise_"]:
                    retry = True
        if n_ik == 0:
            return dict(ok=False, gate="no_ik", attempts=attempts)
        if not retry:
            return dict(ok=False, gate="failed", attempts=attempts)
        dlt += GG.D_STEP


def grasp_e(S, Gr, x, present, sg, meshes, objs_all, q0):
    """pick(X)：介面與回傳格式同 grasp_g17.grasp（chosen 多 fc_bbox/contact_*/area/tip_past_centroid）。"""
    oid = f"O{x}"
    G17.setup(S, present, objs_all)
    supports = [z for z in present if sg["on"][x][z]]
    c = np.array(sg["nodes"][x]["centroid_m"])
    mesh = meshes[x]
    cands, _ = GG.candidates(mesh, c)
    bb = BBox(mesh)
    floor = max([0.0] + [float(meshes[z].vertices[:, 2].max()) for z in supports])
    T = dict(plan_joint=[], cartesian=[]); n0 = S.n_checks; t0 = time.perf_counter()
    res, chosen, plans = [], None, []
    try:
        for i, cd in enumerate(cands):
            if "skipped" in cd:
                res.append(dict(axis=cd["axis"], skipped=cd["skipped"], width=cd["width"])); continue
            P = plan_pose(Gr, bb, mesh, cd, c, floor); P["top"] = float(mesh.vertices[:, 2].max())
            if P["gate"]:
                res.append(dict(axis=cd["axis"], theta=cd["theta"], h_sign=cd["h_sign"], ok=False, gate=P["gate"], ref="support" if supports else "table", area=0.0)); continue
            plans.append((-P["area"], i, cd, P))
        for _, i, cd, P in sorted(plans, key=lambda t: (t[0], t[1])):
            r = eval_cand_e(S, Gr, x, oid, cd, c, P, supports, objs_all, q0, T)
            r.update(axis=cd["axis"], theta=cd["theta"], h_sign=cd["h_sign"], area_plan=P["area"])
            res.append(r)
            if r["ok"]:
                chosen = {k_: r[k_] for k_ in ("axis", "theta", "h_sign", "grasp_point", "prep", "entry", "u", "k", "depth", "depth_centroid",
                                               "bbox_len_u", "depth_fk", "delta", "sign", "close_finger", "contact_finger", "contact_links",
                                               "fc_bbox", "area", "area_max", "tip_past_centroid", "q_grasp", "q_end", "traj")}
                break
    finally:
        S.clear()
    return dict(graspable=chosen is not None, chosen=chosen, supports=supports, candidates=res,
                summary=None if chosen else summarize_e(res), n_checks=S.n_checks - n0,
                t_plan_joint=T["plan_joint"], t_cartesian=T["cartesian"], t_total=round(time.perf_counter() - t0, 3))


def summarize_e(res):
    """沿用 grasp_llm3.summarize；新關卡（no_contact / non_pad_contact）它不認得時另記。"""
    try:
        return G17.summarize(res)
    except Exception as ex:                                             # 不靜默：把原因帶出去
        raise RuntimeError(f"summarize 不支援 g17e 關卡：{ex}") from ex


def patch():
    G17.grasp = grasp_e
