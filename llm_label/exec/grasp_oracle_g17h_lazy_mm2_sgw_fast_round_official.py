#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17h_lazy_mm2_sgw_fast_round_official.py — 同 grasp_oracle_g17h_lazy_mm2_sgw_fast_round_noref.py，只把 IK 用的手臂公式換成官方 UR5e 尺寸
  （exec/ik_ur5e_official.py：解析 IK＋tool_slot_official 取代 generate_candidate_viewpoints.webots_tool_slot_transform_world；使用者 2026-11-15「好」）。
  驗證（scratchpad verify_official_chain.py，201 姿勢）：與 MoveIt FK 的 toolSlot→tool0 轉換最大元素差 5.4e-10、tool0 位置差 0.0 mm（舊 Webots 尺寸 0.94/1.25 mm）；解析 IK 往返 200/200。
  啟動時另斷言 Gripper 標定差 < 1e-6。Webots 手臂（protos/UR5e.proto）不動。以下為原說明：
grasp_oracle_g17h_lazy_mm2_sgw_fast_round_noref.py — 同 grasp_oracle_g17h_lazy_mm2_sgw_fast_round.py，只拿掉預備點精修（refine_moveit）：
  那是我未經核准自行加的步驟（使用者 2026-11-15「好」：拿掉、照核准流程重跑）。放置姿態本身的精修是原規則（grasp_g17.py:311），保留。以下為原說明：
grasp_oracle_g17h_lazy_mm2_sgw_fast_round.py — 安全距離 3 cm 的圓角方塊版 oracle（使用者 2026-11-15「好」）。原檔不改。
以 grasp_oracle_g17h_lazy_mm2_sgw_fast_box（夾取規則、接觸物體 ctx、場景預載）為底，差別：
  1. MoveIt 客戶端＝faithful_v5_round.Server：放大物體＝圓角方塊（歐式 3 cm）；外層重試 MAX_PLAN＝5（同 v4）；RRT 前預檢起點/終點（無效不規劃，記 precheck）。
  2. 交接點距離 d（exec/prep_d_round.py 封閉式，驗證見 scratchpad dprep_verify.py：2421 例 d 處 FCL 30.000–30.010 mm、d−0.5 mm < 30 mm）：
     夾取：預備點＝g − d·u，d＝最小 d ≥ APPROACH_D(0.10) 使
       J1 張爪夾爪 vs 全部物體方塊 ≥ 3 cm 且 J2 合爪(fc)夾爪＋夾著物體方塊 vs 其餘物體 ≥ 3 cm（抬起終點＝預備點），且最低點 ≥ 桌面＋3 cm。
     放置：預備點＝放置姿態沿 −u 退 d，J3 合爪夾爪＋夾著物體 vs 其餘物體、J4 張爪夾爪 vs 其餘物體＋放好的物體（退回終點＝預備點），同上。
     夾爪＝grasp_g17f.GRIP_ALL 全部 link 的 URDF 碰撞網格（隨 tool0 剛體平移者）；手臂其餘 link 由 MoveIt 檢查（預檢終點）。
     方塊＝MoveIt 場景中同一份（S.box，底座座標 → 世界座標加 C.BASE），與規劃用的是同一組。
     同一候選（g,u,k,fc）在同一請求內只算一次（不同 IK 解共用）。
  3. 預備點關節角：Webots 鏈 IK（同原規則，種子 q_g／q_pl，取最近），不精修。
  4. 每題開始：{"cmd":"reset"}（同 box3：清跨題 FK 記錄）；{"cmd":"home_check","scene"} → 初始場景全部物體圓角＋TABLE_PAD 下檢查 HOME，
     回 {valid, contacts}（使用者：起點不符 3 cm 的題目不執行，由呼叫端判定）。
記錄：夾取 path_f 每次嘗試加 prep_d、prep_by（決定 d 的條件）、t_prep_d；chosen["prep"]＝實際預備點；放置 attempts 同。
⚠ 題目設計不夠嚴謹，暫時驗證。3 cm 為使用者指定。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_g17h_lazy_mm2_sgw_fast_box as OB  # noqa: E402  (import 即套用 box 版全部替換)
import faithful as F                                   # noqa: E402
import faithful_v2 as F2                               # noqa: E402
import faithful_v4_box as F4                           # noqa: E402
import faithful_v5_round as F5                         # noqa: E402
import grasp_g17 as G17                                # noqa: E402
import grasp_g17f as Ff                                # noqa: E402
import grasp_g17h_lazy as GL                           # noqa: E402
import grasp_gen_v3 as GG3                             # noqa: E402
import grasp_oracle_g17c as O17c                       # noqa: E402
import prep_d_round as PD                              # noqa: E402
import stage1b_cartesian as B                          # noqa: E402

C, S1 = G17.C, G17.S1
if GL.Ff is not Ff or GL.B is not B or F2.Server is not F4.Server:
    raise RuntimeError("模組鏈與預期不同")
F2.Server = F5.Server
import ik_ur5e_official as IKO                          # noqa: E402
if S1.G is not C.G or C.ik_all.__module__ != "ik_ur5e_webots":
    raise RuntimeError("替換前 IK 不是 ik_ur5e_webots")
S1.G.webots_tool_slot_transform_world = IKO.tool_slot_official   # 數值 IK（退回）、errs、Gripper 標定、相機 FK 全部改用官方尺寸
C.ik_all = IKO.ik_all
if Ff.C is not C or GL.C is not C:
    raise RuntimeError("C 模組不一致")
R_ = F5.PAD
Z_TOP = float(C.BASE[2])                               # table_link 碰撞方塊頂（中心 BASE−0.05、高 0.1；faithful_v4_box.TABLE_BOX）
STAT = list(Ff.STATIC)                                 # 不隨 finger 動：base、wrist_3、camera
MOVE = [n for n in Ff.GRIP_ALL if n not in STAT]
_gripper_box = G17.Gripper                             # OB.gripper_pre
_ST = {}


# ── 固定資料（夾爪本身；與場景無關，啟動時算好） ──
def gripper_fixed(S):
    if _ST:
        raise RuntimeError("Gripper 建立兩次")
    Gr = _gripper_box(S)
    if Gr.spread > 1e-6:
        raise RuntimeError(f"官方尺寸公式與 MoveIt 不一致：Gripper 標定差 {Gr.spread:.2e}")
    H = Ff.hand(S, Gr)
    for f in np.arange(0.0, F.FINGER_MAX, G17.CLOSE_STEP):
        Gr.pads_tool0(float(f)); H.rel(float(f))
    LB = {}
    for n in Ff.GRIP_ALL:
        _, To, m = H.geoms[n]
        LB[n] = (np.c_[np.array(m.vertices, float), np.ones(len(m.vertices))] @ To.T, np.array(m.faces), np.array(m.edges_unique),
                 np.array(m.faces_unique_edges))
    _ST.update(S=S, Gr=Gr, H=H, LB=LB, fixed=dict(pads=set(Gr._pads), fc=set(Gr._fc), hand=set(H._c)))
    return Gr


def reset():
    if not _ST:
        raise RuntimeError("reset 在 Gripper 建立前")
    Gr, H, fx = _ST["Gr"], _ST["H"], _ST["fixed"]
    rm = {}
    for name, d in (("pads", Gr._pads), ("fc", Gr._fc), ("hand", H._c)):
        ks = [k for k in d if k not in fx[name]]
        for k in ks:
            del d[k]
        if set(d) != fx[name]:
            raise RuntimeError(f"{name} 清除後 key 不等於固定 key")
        rm[name] = len(ks)
    return dict(ok=True, removed=rm, fixed={k: len(v) for k, v in fx.items()})


def home_check(sc):
    S = _ST["S"]
    sg, meshes, _ = GG3.load_scene(sc)
    present = sorted(meshes)
    objs = {i: F.obj_msg(f"O{i}", meshes[i], C.BASE) for i in present}
    try:
        G17.setup(S, present, objs)
        S.ctx = set(); S.ensure("rrt")
        r = F4._V2.rpc(S, cmd="check", states=[dict(q=list(map(float, S1.HOME_DEG)), finger=0.0)])["results"][0]
    finally:
        S.clear()
    return dict(valid=r["valid"], contacts=r["contacts"][:6])


# ── d 的封閉式 ──
def hand_body(T0, f, links):
    """tool0 世界位姿 T0、finger f 時 links 的剛體（世界座標）。"""
    H, LB = _ST["H"], _ST["LB"]
    rel = H.rel(f)
    return PD.Body.concat([PD.Body((LB[n][0] @ (T0 @ rel[n]).T)[:, :3], *LB[n][1:]) for n in links])


def box_w(S, oid, shift=None):
    """S.box（底座座標：中心、R 欄＝軸、邊長）→ (ax, lo, hi) 世界座標（prep_d_round / grasp_g17e.BBox 形式）。"""
    c, R, sz = S.box[oid]
    c = np.asarray(c, float) + C.BASE + (0 if shift is None else np.asarray(shift, float))
    ax = np.asarray(R, float).T; m = ax @ c
    return ax, m - np.asarray(sz) / 2, m + np.asarray(sz) / 2


def solve_d(parts, w):
    """parts：[(標籤, Body, [(標籤, 方塊)])]。回 (d, 決定 d 的條件標籤或 'min')。"""
    I, lab = [], []
    for pl, body, obs in parts:
        for ol, bx in obs:
            x = PD.intervals(body, w, [bx], R_); I.append(x); lab += [f"{pl}↔{ol}"] * len(x)
        x = PD.table_interval(body, w, Z_TOP, R_); I.append(x); lab += [f"{pl}↔table"] * len(x)
    I = np.concatenate(I)
    d, who = PD.min_clear(I, B.APPROACH_D)
    return d, ("min" if who is None else lab[who])


def d_pick(S, x, g, u, k, fc, present):
    oid = f"O{x}"
    T0 = S1.tcp_frame(g, u, k) @ _ST["Gr"].X
    allb = [(f"O{z}", box_w(S, f"O{z}")) for z in present]
    oth = [(l, b) for l, b in allb if l != oid]
    held = PD.body_from_box(*box_w(S, oid))
    return solve_d([("hand_static", hand_body(T0, 0.0, STAT), allb), ("hand_open", hand_body(T0, 0.0, MOVE), allb),
                    ("hand_closed", hand_body(T0, fc, MOVE), oth), ("held", held, oth)], -np.asarray(u, float))


def d_place(S, x, T0, u, fc, present, dd):
    oid = f"O{x}"
    oth = [(f"O{z}", box_w(S, f"O{z}")) for z in present if z != x]
    hb = box_w(S, oid, dd)
    return solve_d([("hand_static", hand_body(T0, 0.0, STAT), oth + [("placed", hb)]),
                    ("hand_closed", hand_body(T0, fc, MOVE), oth), ("held", PD.body_from_box(*hb), oth),
                    ("hand_open", hand_body(T0, 0.0, MOVE), oth + [("placed", hb)])], -np.asarray(u, float))


# ── 夾取路徑（grasp_g17f.path_f 複本，預備點改 d＋精修） ──
def path_f_round(S, x, oid, g, p_pre, u, k, e, q_g, q0, fc, supports, objs_all, T):
    if not np.allclose(p_pre, g - B.APPROACH_D * u, atol=1e-12):
        raise RuntimeError("p_pre 不是原規則 g − APPROACH_D·u")
    key = (tuple(np.round(g, 12)), tuple(np.round(u, 12)), tuple(np.round(k, 12)), round(float(fc), 12))
    if key not in S._dmemo:
        t0_ = time.perf_counter(); present = sorted(int(o[1:]) for o in S.world if o.startswith("O"))
        S._dmemo[key] = (*d_pick(S, x, g, u, k, fc, present), round(time.perf_counter() - t0_, 4))
    d, by, tdd = S._dmemo[key]
    info = dict(prep_d=d, prep_by=by, t_prep_d=tdd)
    if d is None:                                    # 2026-11-20：沿 −u 找不到合格預備點（如水平後退、夾爪離桌 <3 cm）→ 淘汰，原本 TypeError 中斷整個請求
        return False, dict(gate="no_path", stage="prep_no_d", **info)
    _rpc = G17._rpc
    p2 = g - d * u
    qp = C.ik_all(S1.tcp_frame(p2, u, k), q_g)
    if not qp:
        return False, dict(gate="no_path", stage="prep_no_ik", **info)
    q_prep = qp[0]                                   # 原規則：預備點直接用 Webots IK 解（不精修）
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
    mv = S.check([dict(q=q_end, finger=0.0), dict(q=q_end, finger=max(0.0, fc - 2e-3))])
    moveit_check = [dict(finger=f_, valid=r_["valid"], contacts=r_["contacts"][:6]) for f_, r_ in zip((0.0, max(0.0, fc - 2e-3)), mv)]
    S.attach(oid, q_end, fc)
    try:
        S.acm([(oid, "table_link")] + [(oid, f"O{z}") for z in supports])
        up = _rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=q_end, finger=fc), link="tool0", waypoints=[t0], eef_step=0.01)
    finally:
        S.acm(); S.detach(oid, q_end, fc); S.scene([objs_all[x]], [oid])
    if not up["ok"]:
        return False, dict(gate="no_path", stage="cartesian_lift", fraction=up["fraction"], **info)
    S._last_prep = (p2.tolist(), d, by)
    return True, dict(gate="ok", q_prep=q_prep, q_grasp=q_end, depth_fk=depth_fk, q_end=up["points"][-1], moveit_check=moveit_check, **info,
                      traj=[dict(kind="rrt", finger=0.0, **G17.seg(pj)), dict(kind="cartesian", finger=0.0, **G17.seg(dn)),
                            dict(kind="gripper", finger_from=0.0, finger_to=fc),
                            dict(kind="cartesian", finger=fc, attached=oid, **G17.seg(up))])


_grasp_b = G17.grasp                                   # OB.grasp_box


def grasp_round(S, Gr, x, *a, **k):
    S._dmemo, S._last_prep = {}, None
    r = _grasp_b(S, Gr, x, *a, **k)
    if r["chosen"] is not None:
        if S._last_prep is None:
            raise RuntimeError("有 chosen 但沒有成功的 path_f_round")
        r["chosen"]["prep"], r["chosen"]["prep_d"], r["chosen"]["prep_by"] = S._last_prep
    return r


# ── 放置（grasp_g17.place 複本，預備點改 d＋精修） ──
def place_round(S, x, present, meshes, objs_all, q0, grip, dd):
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
        T0w = np.eye(4); T0w[:3, :3] = R_g; T0w[:3, 3] = p_t + C.BASE      # 放置時 tool0 世界位姿（MoveIt）
        t0_ = time.perf_counter(); d, by = d_place(S, x, T0w, u, fc, present, dd)
        info = dict(prep_d=d, prep_by=by, t_prep_d=round(time.perf_counter() - t0_, 4))
        if d is None:                                # 2026-11-20：同夾取端，找不到合格預備點 → 這個放置點不通過（原本 TypeError）
            attempts.append(dict(gate="no_path", stage="prep_no_d", **info))
            return dict(ok=False, gate="failed", attempts=attempts, dd=dd.tolist(), t_total=round(time.perf_counter() - t_start, 3))
        p2_t = p_t - d * u
        for q_pl in qs:
            r = S.check([dict(q=q_pl, finger=fc)])[0]
            if not r["valid"]:
                o = G17._objs_in(r["contacts"], oid)
                attempts.append(dict(gate="collision", objs=[b for b in o if b != "target"] or ["robot"], held_contact="target" in o,
                                     contacts=r["contacts"][:6], **info)); continue
            qp = C.ik_all(S1.tcp_frame(g2 - d * u, u, k), q_pl)
            if not qp:
                attempts.append(dict(gate="no_path", stage="prep_no_ik", **info)); continue
            q_pp = qp[0]                             # 原規則：預備點直接用 Webots IK 解（不精修）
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
                attempts.append(dict(gate="no_path", stage="cartesian_retreat", fraction=up["fraction"], **info))
                hold(); continue
            return dict(ok=True, gate="ok", dd=dd.tolist(), q_place=q_low, q_end=up["points"][-1], placed_err=err, attempts=attempts, **info,
                        traj=[dict(kind="rrt", finger=fc, attached=oid, **G17.seg(pj)), dict(kind="cartesian", finger=fc, attached=oid, **G17.seg(dn)),
                              dict(kind="gripper", finger_from=fc, finger_to=0.0), dict(kind="cartesian", finger=0.0, **G17.seg(up))],
                        t_total=round(time.perf_counter() - t_start, 3))
        return dict(ok=False, gate="failed", attempts=attempts, dd=dd.tolist(), t_total=round(time.perf_counter() - t_start, 3))
    finally:
        S.clear()


class _Stdin:
    def __init__(self, src):
        self.src = src

    def __iter__(self):
        for line in self.src:
            s = line.strip()
            if s:
                d = json.loads(s)
                if d.get("cmd") == "reset":
                    print(json.dumps(reset()), flush=True); continue
                if d.get("cmd") == "home_check":
                    try:
                        r = home_check(d["scene"])
                    except Exception as e:
                        r = dict(error=f"{type(e).__name__}: {e}")
                    print(json.dumps(r), flush=True); continue
            yield line


Ff.path_f, G17.grasp, G17.Gripper, OB._place0 = path_f_round, grasp_round, gripper_fixed, place_round

if __name__ == "__main__":
    sys.stdin = _Stdin(sys.stdin)
    O17c.main()
