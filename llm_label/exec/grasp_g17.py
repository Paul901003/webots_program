#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_g17.py — g17 的 pick / place 幾何＋MoveIt 檢查（使用者 2026-11-08 確認 g17 規格；grasp_llm3.py 不改）。

與 grasp_llm3（g12）的差別：
  1. 執行端 faithful_v2（moveit_faithful_server_v2）：被夾物體 attach/detach（MoveIt Task Constructor 官方 pick/place 順序）：
     pick：合爪 → attach → ACM 允許(物,桌面)(物,支撐物) → 直線抬起 → 取消；
     place：下放（不允許物碰桌面/底座；放置高度＋PLACE_OFFSET 0.1 mm，官方 place_surface_offset）→ 開爪（每 0.05 rad 檢查，允許夾爪↔物）
            → detach → 取消夾爪↔物 → 直線退回。
  2. 每段從上一動作結束的姿態 q0 出發（RRT start＝q0；IK 解依與 q0 距離排序）。
  3. 夾入深度由深往淺：深度 s＝合爪後兩指墊中點（FK）沿接近方向 u 到入口點 e 的距離；
     s 從「指墊中點＝質心」(|c−e|) 起，每次 −DEPTH_STEP 5 mm，最淺 min(PAD_HALF, |c−e|)（合爪指墊後緣貼入口表面）。
     TCP g 由反覆計算求得：g = e + (s − Δ(fc))·u（＋上抬），Δ＝合爪 fc 時指墊中點相對 TCP 的前移（FK），fc＝依物體寬度二分的合爪角；
     |Δ 變化| < 1 mm 收斂，否則 raise。
  4. 開爪指墊位置用 FK（g12 用 OPEN_HALF 0.07 方塊近似）。入口點仍對**凸包**打射線（同 g12）：原始網格對凹物體
     （例：stkb3_scene0004 杯子，射線穿杯口打到杯底內側，入口在質心後 26.8 mm）不成立，使用者 2026-11-08 決定用凸包，
     只當量深度的基準點，所有碰撞檢查仍是原始網格。
     指墊碰撞方塊 0.03×0.07×0.0075（robotiq_2f_140.xacro inner_finger_pad collision），中心＝pad link 原點。
  5. place 也檢查手臂運動（LLM³ 關卡順序 ① 放置姿態 IK → ② 放置姿態碰撞 → ③ 路徑）。
     放置姿態：tool0 目標＝夾取時 MoveIt tool0＋dd（附著物相對 tool0 由 MoveIt 決定）；Webots IK 解再用 MoveIt FK 精修（refine_moveit），
     因兩套運動學差約 0.7 mm > 0.1 mm 間隙（2026-11-08 實測：未精修時 O1↔table_link 深度 0 被判碰撞）。
其餘候選規則同 grasp_llm3 / grasp_gen（OBB 兩軸 × θ 90/75/60/45 × h±、MAX_W 0.12、TABLE_CLEAR 5 mm、MIN_OVERLAP 1 cm、D_STEP 5 mm、
  APPROACH_D 0.1 m、合爪每 0.05 rad、RRT 10 s × 10）。
座標：網格與 tcp_frame 用 Webots 世界座標；MoveIt 用底座座標（world − C.BASE）。
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_gen as GG                         # noqa: E402
import grasp_llm3 as GL                        # noqa: E402

S1, B, C, D = GG.S1, GG.B, GG.C, GG.D
CLOSE_STEP, PLAN_TIME, PLAN_ATTEMPTS = GL.CLOSE_STEP, GL.PLAN_TIME, GL.PLAN_ATTEMPTS
DEPTH_STEP = 0.005
PLACE_OFFSET = 0.0001
PAD_SIZE = np.array([0.03, 0.07, 0.0075])
TCP_ITER, TCP_TOL = 6, 0.001
CALIB_TOL = 1.5e-3
REFINE_ITER = 20
CALIB_Q = [S1.HOME_DEG, [10, -80, 70, -80, -90, 20], [-30, -60, 100, -120, -90, -45], [45, -100, 60, -50, -80, 90]]
_objs_in, _rpc, summarize = GL._objs_in, GL._rpc, GL.summarize


def _mat(t):
    T = np.eye(4); T[:3, :3] = F.quat_to_mat(t[3:]); T[:3, 3] = t[:3]; return T


class Gripper:
    """夾爪幾何（FK）：toolSlot（Webots 鏈，IK 用）→tool0（MoveIt）轉換 X＝4 個姿態平均（各姿態與平均的最大元素差須 < CALIB_TOL 1.5e-3；
    2026-11-08 實測 8.5e-4，兩套運動學模型的差）、各 finger 角時指墊相對 tool0 的位姿。"""

    def __init__(self, S):
        self.S, Xs = S, []
        for q in CALIB_Q:
            T_ts = S1.G.webots_tool_slot_transform_world(list(np.radians(q)))
            t0 = np.array(S.fk(q, 0.0, ["tool0"])["tool0"]); t0[:3] += C.BASE
            Xs.append(np.linalg.inv(T_ts) @ _mat(t0))
        Xm = np.mean(Xs, axis=0); U, _, Vt = np.linalg.svd(Xm[:3, :3]); Xm[:3, :3] = U @ Vt
        self.spread = max(float(np.max(np.abs(X - Xm))) for X in Xs)     # Webots 鏈與 MoveIt URDF 的差（RESULT §4：< 1 mm 量級）
        if self.spread > CALIB_TOL:
            raise RuntimeError(f"toolSlot→tool0 轉換在不同姿態不一致（{self.spread:.2e}）")
        self.X, self._pads, self._fc = Xm, {}, {}

    def pads_tool0(self, f):
        key = round(float(f), 5)
        if key not in self._pads:
            q = S1.HOME_DEG
            p = self.S.fk(q, key, ["tool0", F.PAD_L, F.PAD_R])
            Ti = np.linalg.inv(_mat(np.array(p["tool0"])))
            self._pads[key] = [Ti @ _mat(np.array(p[n])) for n in (F.PAD_L, F.PAD_R)]
        return self._pads[key]

    def pads_world(self, g, u, k, f):
        T = S1.tcp_frame(g, u, k) @ self.X
        return [T @ P for P in self.pads_tool0(f)]

    def corners(self, g, u, k, f):
        out = []
        for P in self.pads_world(g, u, k, f):
            for sx in (-0.5, 0.5):
                for sy in (-0.5, 0.5):
                    for sz in (-0.5, 0.5):
                        out.append((P @ np.array([sx * PAD_SIZE[0], sy * PAD_SIZE[1], sz * PAD_SIZE[2], 1.0]))[:3])
        return np.array(out)

    def shift(self, f, u=np.array([0, 0, -1.0]), k=np.array([1.0, 0, 0])):
        """合爪 f 時兩指墊中點相對 TCP 沿 u 的前移 Δ（與手臂姿態無關；用任意 g,u,k 算再投影）。"""
        g = np.zeros(3)
        P = self.pads_world(g, u, k, f)
        mid = (P[0][:3, 3] + P[1][:3, 3]) / 2
        return float((mid - g) @ u)

    def fc(self, width):
        key = round(float(width), 5)
        if key not in self._fc:
            self._fc[key] = F.close_angle(self.S, S1.HOME_DEG, key)[0]
        return self._fc[key]


def solve_tcp(Gr, mesh_x, e, u, k, s, dlt):
    """給深度 s 與上抬 dlt，反覆求 TCP g、合爪角 fc、寬度、Δ。寬度/合爪角求不到 → raise RuntimeError（呼叫端記 no_grasp_width）。"""
    top = float(mesh_x.vertices[:, 2].max()); dz = np.array([0, 0, dlt]); Dl = 0.0
    for _ in range(TCP_ITER):
        g = e + (s - Dl) * u + dz
        z = Gr.corners(g, u, k, 0.0)[:, 2]
        w, _ = F.grasp_width(mesh_x, k, float(z.min()), min(float(z.max()), top))
        fc = Gr.fc(w)
        Dn = Gr.shift(fc, u, k)
        if abs(Dn - Dl) < TCP_TOL:
            return e + (s - Dn) * u + dz, fc, w, Dn
        Dl = Dn
    raise ValueError(f"TCP 反覆計算未收斂（s={s:.4f}, dlt={dlt:.4f}）")


def pad_depth(S, q, f, e, u):
    """實際（MoveIt FK）合爪 f 時兩指墊中點沿 u 到 e 的距離。"""
    p = S.fk(q, f, [F.PAD_L, F.PAD_R])
    mid = (np.array(p[F.PAD_L][:3]) + np.array(p[F.PAD_R][:3])) / 2 + C.BASE
    return float((mid - e) @ u)


def _pose(S, q, f):
    t = np.array(S.fk(q, f, ["tool0"])["tool0"]); return t[:3], F.quat_to_mat(t[3:])


def refine_moveit(S, q, f, p_t, R_t):
    """以 MoveIt FK 把 q 精修到 tool0 目標（底座座標 p_t、R_t）；Gauss-Newton＋數值 Jacobian。
    Webots 鏈（IK 用）與 MoveIt URDF 差約 0.7 mm（Gripper 標定），放置 0.1 mm 間隙需要 MoveIt 一致的位姿。收斂 1e-5 m / 1e-4 rad，否則回 None。"""
    from scipy.spatial.transform import Rotation as Rot
    q = np.array(q, float)
    for _ in range(REFINE_ITER):
        p, R = _pose(S, q, f)
        err = np.r_[p_t - p, Rot.from_matrix(R_t @ R.T).as_rotvec()]
        if np.linalg.norm(err[:3]) < 1e-5 and np.linalg.norm(err[3:]) < 1e-4:
            return list(q)
        J = np.zeros((6, 6)); h = 1e-4
        for i in range(6):
            q2 = q.copy(); q2[i] += np.degrees(h); p2, R2 = _pose(S, q2, f)
            J[:3, i] = (p2 - p) / h; J[3:, i] = Rot.from_matrix(R2 @ R.T).as_rotvec() / h
        q = q + np.degrees(np.linalg.lstsq(J, err, rcond=None)[0])
    return None


def seg(r):
    return dict(points=r["points"], times=r.get("times"))


def try_ik(S, x, oid, g, p_pre, u, k, fc, e, q_g, q0, supports, objs_all, T):
    """單一夾取 IK 解：② 終點碰撞 → ③ RRT(q0→預備點)/下探/合爪/attach/抬起。結束時 detach、目標回原位、ACM 回基準。"""
    r = S.check([dict(q=q_g, finger=0.0)])[0]
    if not r["valid"]:
        o = _objs_in(r["contacts"], oid); others = [b for b in o if b != "target"]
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
              planning_time=PLAN_TIME, attempts=PLAN_ATTEMPTS)
    if not pj["ok"]:
        return False, dict(gate="no_path", stage="rrt_to_prep", error_code=pj["error_code"])
    t0 = S.fk(q_prep, 0.0, ["tool0"])["tool0"]
    t_g = list(np.array(t0[:3]) + (g - p_pre)) + list(t0[3:])
    dn = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=q_prep, finger=0.0), link="tool0", waypoints=[t_g], eef_step=0.01)
    if not dn["ok"]:
        return False, dict(gate="no_path", stage="cartesian_descend", fraction=dn["fraction"])
    q_end = dn["points"][-1]
    mids = [float(f) for f in np.arange(CLOSE_STEP, fc, CLOSE_STEP)] + [fc]
    S.acm([(l, oid) for l in F.GRIPPER_LINKS])
    rm = S.check([dict(q=q_end, finger=f) for f in mids])
    S.acm()
    bad = [i for i, v in enumerate(rm) if not v["valid"]]
    if bad:
        o = _objs_in(rm[bad[0]]["contacts"], oid)
        raise_ = "table" in o or any(b in {f"O{z}" for z in supports} for b in o)
        return False, dict(gate="closing_contact", objs=o, finger=mids[bad[0]], close=fc, raise_=raise_,
                           contacts=rm[bad[0]]["contacts"][:6])
    depth_fk = pad_depth(S, q_end, fc, e, u)
    S.attach(oid, q_end, fc)
    try:
        S.acm([(oid, "table_link")] + [(oid, f"O{z}") for z in supports])
        up = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=q_end, finger=fc), link="tool0", waypoints=[t0], eef_step=0.01)
    finally:
        S.acm(); S.detach(oid, q_end, fc); S.scene([objs_all[x]], [oid])
    if not up["ok"]:
        return False, dict(gate="no_path", stage="cartesian_lift", fraction=up["fraction"])
    return True, dict(gate="ok", q_prep=q_prep, q_grasp=q_end, close_finger=fc, depth_fk=depth_fk, q_end=up["points"][-1],
                      traj=[dict(kind="rrt", finger=0.0, **seg(pj)), dict(kind="cartesian", finger=0.0, **seg(dn)),
                            dict(kind="gripper", finger_from=0.0, finger_to=fc),
                            dict(kind="cartesian", finger=fc, attached=oid, **seg(up))])


def eval_cand(S, Gr, x, oid, cand, c, mesh_x, meshes, supports, objs_all, q0, T):
    """一個候選：深度由深往淺；每個深度內上抬規則同 grasp_llm3。回傳 dict(ok, gate, depths=[...], attempts=[...])。"""
    u, a = cand["u"], cand["a"]
    e = D.entry_point(mesh_x.convex_hull, c, u)                         # 凸包（使用者 2026-11-08 選；只當深度基準，碰撞全用原始網格）
    dc = float((c - e) @ u)
    if dc < 0:
        raise ValueError(f"入口點在質心之後（{dc:.4f}）")
    s_min = min(GG.PAD_HALF, dc)
    depths = [dc - i * DEPTH_STEP for i in range(int(np.floor((dc - s_min) / DEPTH_STEP + 1e-9)) + 1)]
    if depths[-1] - s_min > 1e-9:
        depths.append(s_min)
    top = float(mesh_x.vertices[:, 2].max())
    floor = max([0.0] + [float(meshes[z].vertices[:, 2].max()) for z in supports])
    attempts, outs = [], []
    for s in depths:
        dlt, raised_by, res = 0.0, ("support" if supports else "table"), None
        while res is None:
            try:
                g, fc, w, Dl = solve_tcp(Gr, mesh_x, e, u, a, s, dlt)
            except RuntimeError as ex:                                  # 寬度/合爪角求不到
                attempts.append(dict(gate="no_grasp_width", depth=s, delta=dlt, err=str(ex))); res = "no_grasp_width"; break
            zmin = float(Gr.corners(g, u, a, 0.0)[:, 2].min())
            if zmin < floor + GG.TABLE_CLEAR:
                dlt += GG.D_STEP; continue
            if zmin > top - GG.MIN_OVERLAP:
                res = f"no_grasp_height_{raised_by}"; break
            p_pre = g - B.APPROACH_D * u
            n_ik, retry = 0, False
            for sgn in (1, -1):
                k = sgn * a
                for q_g in C.ik_all(S1.tcp_frame(g, u, k), q0):
                    n_ik += 1
                    ok, rec = try_ik(S, x, oid, g, p_pre, u, k, fc, e, q_g, q0, supports, objs_all, T)
                    rec.update(sign=sgn, delta=round(dlt, 4), depth=round(s, 4), width=w, shift=Dl)
                    attempts.append(rec)
                    if ok:
                        return dict(ok=True, gate="ok", grasp_point=g.tolist(), prep=p_pre.tolist(), entry=e.tolist(), u=u.tolist(),
                                    k=k.tolist(), depth=s, depth_centroid=dc, delta=dlt, sign=sgn, depths_tried=outs + [dict(depth=s, res="ok")],
                                    attempts=attempts, **{k_: v for k_, v in rec.items() if k_ not in ("sign", "delta", "gate", "depth")})
                    if rec["gate"] == "closing_contact":
                        if rec["raise_"]:
                            retry = True
                            if "table" not in rec["objs"]:
                                raised_by = "support"
                        else:
                            rec["gate"], rec["stage"] = "no_path", "closing"
            if n_ik == 0:
                res = "no_ik"
            elif not retry:
                res = "failed"
            else:
                dlt += GG.D_STEP
        outs.append(dict(depth=s, res=res))
    rs = [o["res"] for o in outs]
    gate = ("failed" if "failed" in rs else "no_ik" if "no_ik" in rs else
            "no_grasp_height" if any(r.startswith("no_grasp_height") for r in rs) else "failed")
    ref = "support" if "no_grasp_height_support" in rs else "table"
    return dict(ok=False, gate=gate, ref=ref, depth_centroid=dc, depths_tried=outs, attempts=attempts)


def setup(S, present, objs_all):
    S.clear()
    w = S.scene([objs_all[i] for i in present], []); S.acm()
    if sorted(int(o[1:]) for o in w if o.startswith("O")) != sorted(present):
        raise RuntimeError(f"world 物體 {w} != present {present}")


def grasp(S, Gr, x, present, sg, meshes, objs_all, q0):
    """pick(X)：場景＝present 全部（目前位置）；從 q0 出發。回傳 dict(graspable, chosen, candidates, summary, ...)。"""
    oid = f"O{x}"
    setup(S, present, objs_all)
    supports = [z for z in present if sg["on"][x][z]]
    c = np.array(sg["nodes"][x]["centroid_m"])
    cands, _ = GG.candidates(meshes[x], c)
    T = dict(plan_joint=[], cartesian=[]); n0 = S.n_checks; t0 = time.perf_counter()
    res, chosen = [], None
    try:
        for cd in cands:
            if "skipped" in cd:
                res.append(dict(axis=cd["axis"], skipped=cd["skipped"], width=cd["width"])); continue
            r = eval_cand(S, Gr, x, oid, cd, c, meshes[x], meshes, supports, objs_all, q0, T)
            r.update(axis=cd["axis"], theta=cd["theta"], h_sign=cd["h_sign"])
            res.append(r)
            if r["ok"]:
                chosen = {k_: r[k_] for k_ in ("axis", "theta", "h_sign", "grasp_point", "prep", "entry", "u", "k", "depth",
                                               "depth_centroid", "depth_fk", "delta", "sign", "close_finger", "q_grasp", "q_end", "traj")}
                break
    finally:
        S.clear()
    return dict(graspable=chosen is not None, chosen=chosen, supports=supports, candidates=res,
                summary=None if chosen else summarize(res), n_checks=S.n_checks - n0,
                t_plan_joint=T["plan_joint"], t_cartesian=T["cartesian"], t_total=round(time.perf_counter() - t0, 3))


def place(S, x, present, meshes, objs_all, q0, grip, dd):
    """place(X)：手上 X（夾取時 q_grasp/fc；meshes[x]＝夾取前位置），平移 dd 放下。present 含 x。
    ① 放置姿態 IK → ② 放置姿態碰撞（帶 X）→ ③ 預備點 IK、RRT(q0→預備點)、直線下放、開爪、detach、直線退回。"""
    oid = f"O{x}"
    g, p_pre = np.array(grip["grasp_point"]), np.array(grip["prep"])
    u, k, fc = np.array(grip["u"]), np.array(grip["k"]), grip["close_finger"]
    dd = np.asarray(dd, float); g2, p2 = g + dd, p_pre + dd
    T = dict(plan_joint=[], cartesian=[]); t_start = time.perf_counter(); attempts = []

    def hold():
        setup(S, present, objs_all); S.attach(oid, grip["q_grasp"], fc); S.acm()

    try:
        hold()
        p_g, R_g = _pose(S, grip["q_grasp"], fc)                      # MoveIt：夾取時 tool0（附著位姿即由此定）
        p_t = p_g + dd                                                  # 放置時 tool0 目標＝夾取時＋dd（姿態不變）
        qs = [qr for qr in (refine_moveit(S, q, fc, p_t, R_g) for q in C.ik_all(S1.tcp_frame(g2, u, k), q0)) if qr is not None]
        if not qs:
            return dict(ok=False, gate="no_ik", attempts=attempts, dd=dd.tolist())
        for q_pl in qs:
            r = S.check([dict(q=q_pl, finger=fc)])[0]
            if not r["valid"]:
                o = _objs_in(r["contacts"], oid)
                attempts.append(dict(gate="collision", objs=[b for b in o if b != "target"] or ["robot"], held_contact="target" in o,
                                     contacts=r["contacts"][:6])); continue
            qp = C.ik_all(S1.tcp_frame(p2, u, k), q_pl)
            if not qp:
                attempts.append(dict(gate="no_path", stage="prep_no_ik")); continue
            pj = _rpc(S, T, "plan_joint", cmd="plan_joint", start=dict(q=q0, finger=fc), goal_deg=qp[0],
                      planning_time=PLAN_TIME, attempts=PLAN_ATTEMPTS)
            if not pj["ok"]:
                attempts.append(dict(gate="no_path", stage="rrt_to_prep", error_code=pj["error_code"])); continue
            t0 = S.fk(qp[0], fc, ["tool0"])["tool0"]
            t_g = list(p_t) + list(S.fk(q_pl, fc, ["tool0"])["tool0"][3:])
            dn = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=qp[0], finger=fc), link="tool0", waypoints=[t_g], eef_step=0.01)
            if not dn["ok"]:
                attempts.append(dict(gate="no_path", stage="cartesian_lower", fraction=dn["fraction"])); continue
            q_low = dn["points"][-1]
            opens = [float(f) for f in np.arange(fc - CLOSE_STEP, 0.0, -CLOSE_STEP)] + [0.0]
            S.acm([(l, oid) for l in F.GRIPPER_LINKS])
            ro = S.check([dict(q=q_low, finger=f) for f in opens])
            S.acm()
            bad = [i for i, v in enumerate(ro) if not v["valid"]]
            if bad:
                attempts.append(dict(gate="no_path", stage="opening", finger=opens[bad[0]], objs=_objs_in(ro[bad[0]]["contacts"], oid),
                                     contacts=ro[bad[0]]["contacts"][:6])); continue
            S.detach(oid, q_low, 0.0)
            w = np.array(S.get_world()[oid]) + C.BASE
            err = float(np.max(np.linalg.norm(w - (meshes[x].vertices + dd), axis=1)))
            up = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=q_low, finger=0.0), link="tool0", waypoints=[t0], eef_step=0.01)
            if not up["ok"]:
                attempts.append(dict(gate="no_path", stage="cartesian_retreat", fraction=up["fraction"]))
                hold(); continue
            return dict(ok=True, gate="ok", dd=dd.tolist(), q_place=q_low, q_end=up["points"][-1], placed_err=err, attempts=attempts,
                        traj=[dict(kind="rrt", finger=fc, attached=oid, **seg(pj)), dict(kind="cartesian", finger=fc, attached=oid, **seg(dn)),
                              dict(kind="gripper", finger_from=fc, finger_to=0.0), dict(kind="cartesian", finger=0.0, **seg(up))],
                        t_total=round(time.perf_counter() - t_start, 3))
        return dict(ok=False, gate="failed", attempts=attempts, dd=dd.tolist(), t_total=round(time.perf_counter() - t_start, 3))
    finally:
        S.clear()


def dd_on(meshes, sg, x, j):
    """放到物體 j 上：xy 對準 j 質心、x 最低點高於 j 最高點 PLACE_OFFSET。"""
    cx, cj = np.array(sg["nodes"][x]["centroid_m"]), np.array(sg["nodes"][j]["centroid_m"])
    dz = float(meshes[j].vertices[:, 2].max()) - float(meshes[x].vertices[:, 2].min()) + PLACE_OFFSET
    return [float(cj[0] - cx[0]), float(cj[1] - cx[1]), dz]


def spots_ordered(meshes2, x, present, centroid):
    """桌面空位候選（規則同 grasp_oracle_g12.spot_far：以目前 xy 為原點的 2 cm 網格、放下後重心在工作空間球內、
    與其他物體 xy 凸包最小距離 ≥ CLEAR 2 cm），依 spot_far 的鍵排序（最小距離大者優先、再離目前近、再 dx、dy）。
    回傳 [(dd, dmin)]，dd 的 z 已讓最低點貼桌（未加 PLACE_OFFSET）。
    使用者 2026-11-08：spot_far 只取第一名、可能選到手臂到不了的位置（stkb3_scene0006 O1：距底座 1.048 m）＝選錯；
    改由 oracle 依此順序逐一做放置運動檢查，第一個通過者才是空位。"""
    import grasp_oracle_g11 as O11
    import grasp_oracle_g12 as O12
    from shapely.affinity import translate
    hx = O11.hull(meshes2[x])
    others = [O11.hull(meshes2[i]) for i in present if i != x]
    dz = -float(meshes2[x].vertices[:, 2].min())
    c = np.asarray(centroid, float)
    k = int(np.ceil((np.linalg.norm(c[:2] - O12.WS_CENTER[:2]) + O12.WS_R) / O12.GRID))
    out = []
    for dx in range(-k, k + 1):
        for dy in range(-k, k + 1):
            if np.linalg.norm(c + np.array([dx * O12.GRID, dy * O12.GRID, dz]) - O12.WS_CENTER) > O12.WS_R:
                continue
            h = translate(hx, dx * O12.GRID, dy * O12.GRID)
            dmin = min((h.distance(o) for o in others), default=float("inf"))
            if dmin < O12.CLEAR:
                continue
            out.append(((-dmin, round(float(np.hypot(dx, dy) * O12.GRID), 6), dx, dy), [dx * O12.GRID, dy * O12.GRID, dz], dmin))
    return [(dd, dm) for _, dd, dm in sorted(out, key=lambda t: t[0])]

