#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_closedform_approach.py — 夾取幾何 A/B/E/G 直接計算版（規格 llm_label/experiments/task_design_20261115/SPEC_grasp_closedform.md，
使用者 2026-11-20「好」；§4 G 後退選 b）。★ 新檔；grasp_lazy_approach.py 不改，只在本模組 import 時把 GLA.geometry 換成 geometry_cf
（grasp_lazy_approach.grasp_lazy_approach 呼叫時才查 geometry，所以候選、排序、IK、路徑流程全部沿用）。

時間軸（§0）：全開下探到 g → 在 g 合爪（各側停在指墊碰到 hull 的角度）→ 抬起…。本模組只決定 g 與 f±。
  A 最深 d_c：同 grasp_lazy_approach（夾爪全部 link 在 q=0，PD.intervals 一次；目標物原尺寸方塊、支撐物/桌 +5 mm、其他 +3 cm）。
  B 合爪後退 d_b：會動 link 0→0.7 的 K=7 凸塊（grasp_closedform.swept_pieces，包住真實掃過空間，V2）對支撐物/桌 +5 mm、其他 +3 cm，
    每塊 × 每障礙物 PD.intervals 一次；與 A 的區間合併 min_clear(·, d_c)。不再逐角度。
  E f±：g＝c＋d_b·w，兩片指墊 grasp_closedform.first_contact 直接解（V1/V3）。任一側到 0.7 不碰 → no_contact_angle。
  G：不動部位（底座、wrist_3、camera）在 q=0 對 hull fcl；各側非指墊 link 直接解第一次接觸角 ≤ 該側指墊角 → 觸發。
    觸發 → 後退（§4 b）：非指墊 link 0→0.7 凸塊對目標物原尺寸方塊 PD.intervals，與 A、B 區間合併 min_clear(·, d_b)＝d_g；
    hull ⊂ 方塊 → 在 d_g 非指墊整段合爪都不碰 hull；在 d_g 重算 E，再驗 G（不過 raise：違反構造）。d_g > S_BACK → nonpad_backoff_exceeded。
  G 計算（2026-11-20 改，G_MODE="fast"）：非指墊 link 只看 0→該側指墊角；先 fcl 凸塊粗篩，碰到才精確解（判定與 full 等價，
    驗證 experiments/task_design_20261115/closedform/verify_g_fast.py）。
  E 計算（2026-11-20 改，E_MODE="fast"）：指墊依角度順序逐段凸塊，只對與該段有交集的 hull 三角形精確解（_pad_fast；
    驗證 experiments/task_design_20261115/closedform/verify_e_fast.py）。
  D：拿掉（E 成功即兩指墊在 ≤0.7 碰到 hull，D 必成立；§1 F5）。between_finger 欄位記 None。
啟動檢查：夾爪各會動 link 的 FK（Hand.rel，oracle 的 S.fk）與 gripper_kin（nodup xacro）在 q=0、0.35、0.7 差 ≤ 1e-6，否則 raise。
"""
import sys
import time
from pathlib import Path

import fcl
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_closedform as CF          # noqa: E402
import grasp_g17f as Ff                # noqa: E402
import grasp_lazy_approach as GLA      # noqa: E402
import gripper_kin as GK               # noqa: E402
import prep_d_round as PD              # noqa: E402

OFF, S1 = GLA.OFF, GLA.S1
FMAX, S_BACK, K = GLA.FMAX, GLA.S_BACK, 7
MOVE = [n for n in Ff.GRIP_ALL if n not in Ff.STATIC]
_C = {}
E_MODE = "fast"       # "fast"＝指墊依角度順序逐段凸塊找交到的 hull 三角形，只對這些三角形精確解（2026-11-20 使用者「好」）；"full"＝整個 hull 精確解
G_MODE = "fast"       # "fast"＝fcl 凸塊粗篩＋碰到才精確解（2026-11-20 使用者「是」）；"full"＝每個非指墊 link 都精確解到 0.7（V6 版，等價驗證用）
A_MODE = "exact"      # "exact"＝PD.intervals；"scan"＝_A_scan（2026-11-20 使用者「是」）
A_COMPARE = False      # True＝scan 時另算 exact 只記錄，並斷言兩者關卡相同、scan d_c ≥ exact 且差 ≤ SCAN_STEP＋EPS
A_LOW = -1.0           # A 往內推的下限（m）；推到這裡都沒碰 → no_contact（exact 版無下限）
B_MODE = "exact"      # "exact"＝PD.intervals 精確區間（§3）；"scan"＝後退距離每 SCAN_STEP 用 fcl 查一次（2026-11-20 使用者「是」：比照 MoveIt 路徑檢查逐點）
SCAN_STEP = 0.001      # scan 的後退格距（m），使用者 2026-11-20 同意 1 mm
B_COMPARE = False      # True＝scan 時另算 exact 結果只記錄（t_B_exact 不計入 t_B），並斷言 scan 答案不落在 exact 禁止區間內、且 ≥ exact
NMAXC = 10 ** 6        # fcl 接觸數上限（達到即 raise）
SEG_W = 0.1            # 粗篩凸塊每段角寬（rad）；同 B 的 K=7 段寬（0.7/7），V2 已驗包住
_TIMES = []            # 每次 geometry_cf 的計時（含 log 標 not_computed 者），由 grasp_oracle_pp_closedform 每次夾取寫出


def _setup(H):
    """一次性：tool0→夾爪底座、FK 一致性、凸塊剛體（底座座標）。"""
    if id(H) in _C:
        return _C[id(H)]
    relB = H.rel(0.0)[GK.BASE]
    err = max(np.abs(H.rel(q)[L] - relB @ GK.rel(L, q)).max() for L in MOVE for q in (0.0, 0.35, FMAX))
    if err > 1e-6:
        raise RuntimeError(f"oracle FK 與 gripper_kin 不一致：{err}")
    pieces = {L: CF.swept_pieces(GK.motion_coef(np.eye(4), L, H.geoms[L][1]), H.geoms[L][2], FMAX, K) for L in MOVE}
    body = lambda links: PD.Body.concat([PD.body_from_trimesh(m, np.eye(4)) for L in links for _, _, m in pieces[L]])
    allb = body(MOVE); gall = fcl.BVHModel(); gall.beginModel(len(allb.V), len(allb.F))
    gall.addSubModel(np.asarray(allb.V, float), np.asarray(allb.F, np.int32)); gall.endModel()
    PN, PO = [], []                         # 每個凸塊的面平面（底座座標）：n·x ≤ o 為內側；pid＝凸塊編號
    for L in MOVE:
        for _, _, m in pieces[L]:
            n = np.asarray(m.face_normals, float); PN.append(n); PO.append((n * np.asarray(m.vertices, float)[np.asarray(m.faces)[:, 0]]).sum(1))
    pid = np.concatenate([np.full(len(n), i) for i, n in enumerate(PN)])
    _C[id(H)] = dict(relB=relB, all=allb, all_fcl=gall, planes=(np.concatenate(PN), np.concatenate(PO), pid, len(PN)),
                     non=body(GLA.HAND_MOV), fk_err=err, pieces=pieces,
                     coefB={L: GK.motion_coef(np.eye(4), L, H.geoms[L][1]) for L in MOVE})
    return _C[id(H)]


def _moved(b, T):
    V = np.c_[b.V, np.ones(len(b.V))] @ T.T
    return PD.Body(V[:, :3], b.F, b.Eu, b.FE)


def _contacts(H, Wb, mesh, links, npair):
    out = {}
    for L in links:
        q, t, st = CF.first_contact(GK.motion_coef(Wb, L, H.geoms[L][1]), H.geoms[L][2], mesh, FMAX)
        out[L] = (q, t); npair[0] += sum(st[k][0] for k in ("VF", "FV", "EE"))
    return out


def _piece_obj(m, Wb):
    V = np.asarray(m.vertices, float) @ Wb[:3, :3].T + Wb[:3, 3]
    g = fcl.BVHModel(); g.beginModel(len(V), len(m.faces)); g.addSubModel(V, np.asarray(m.faces, np.int32)); g.endModel()
    return fcl.CollisionObject(g, fcl.Transform())


def _center_in_pieces(C0, R, t, cw, tol=1e-9):
    """世界座標點 cw 是否在任一凸塊內（凸塊經 R、t 到世界）。用於障礙物方塊整個落在凸塊內、表面不相交的情況。"""
    N, O, pid, npc = C0["planes"]; pb = R.T @ (np.asarray(cw, float) - t)
    out_any = np.zeros(npc, bool); np.logical_or.at(out_any, pid, N @ pb - O > tol)
    return bool((~out_any).any())


def _box_objs(obst):
    out = []
    for l, (ax, lo, hi), r in obst:
        cw = ax.T @ ((lo + hi) / 2); out.append((l, fcl.CollisionObject(fcl.Box(*(hi - lo)), fcl.Transform(ax.T, cw)), r, cw))
    return out


def _A_scan(hb, w, obst, tm):
    """A 逐格版：全開夾爪（hand_body，世界座標 d＝0）從 d＝S_BACK 沿 w 往內推。每個位置 fcl.distance 對每個方塊，餘裕 m＝min(距離 − r)。
    m < 0 → 太近（碰到）：d_c＝上一個不太近的位置。m ≥ SCAN_STEP → 直接往內推 m − EPS_D（0.01 mm，同 exact 版邊界餘量；2026-11-20 原為 1 µm，比對時落在 exact 邊界＋EPS_D 之內而被斷言擋下，改成一致）（純平移，距離變化 ≤ 平移量，這段一定不太近，不漏）；
    m < SCAN_STEP → 往內推 SCAN_STEP（1 mm 逐格，同 B）。回 (關卡或 None, d_c, contact_by, 起點碰到的物體)。"""
    g = fcl.BVHModel(); g.beginModel(len(hb.V), len(hb.F)); g.addSubModel(np.asarray(hb.V, float), np.asarray(hb.F, np.int32)); g.endModel()
    boxes = _box_objs(obst); I3 = np.eye(3)

    def marg(d):
        po = fcl.CollisionObject(g, fcl.Transform(I3, d * w)); tm["dist_A"] = tm.get("dist_A", 0) + len(boxes)
        return [(fcl.distance(po, bo, fcl.DistanceRequest(), fcl.DistanceResult()) - r, l) for l, bo, r, _ in boxes]
    d = S_BACK; ms = marg(d); hits = sorted({l for m, l in ms if m < 0})
    if hits:
        return "approach_start_collision", None, None, hits
    n = 1
    while True:
        m, l = min(ms)
        if m < 0:
            tm["steps_A"] = n; return None, prev, l, None
        prev = d; d -= (m - PD.EPS_D) if m >= SCAN_STEP else SCAN_STEP
        if d < A_LOW:
            tm["steps_A"] = n; return "no_contact", None, None, None
        ms = marg(d); n += 1


def _A_exact(Io, lo_):
    if len(Io) and ((Io[:, 0] < S_BACK) & (S_BACK < Io[:, 1])).any():
        return "approach_start_collision", None, None, sorted({lo_[i] for i in np.where((Io[:, 0] < S_BACK) & (S_BACK < Io[:, 1]))[0]})
    cand = np.where(Io[:, 1] <= S_BACK)[0] if len(Io) else np.zeros(0, int)
    if not len(cand):
        return "no_contact", None, None, None
    j = cand[np.argmax(Io[cand, 1])]
    return None, float(Io[j, 1]) + PD.EPS_D, lo_[j], None


def _B_scan(C0, Wb0, w, obst, d_c, tm):
    """B 逐格版：d＝d_c, d_c+1 mm, …（≤ S_BACK）；每格把 70 個凸塊（包住 0→0.7 合爪掃過空間，V2）整體平移到 d，
    對每個障礙物方塊 fcl.distance < r（或方塊中心落在凸塊內）即太近 → 下一格；第一個全部不太近的格子＝d_b。
    回 (d_b 或 None, 最後一次擋住的障礙物標籤, 試的格數)。A 已保證全開剛體在 [d_c, S_BACK] 不在 A 的禁止區間（d_c 取所有 ≤S_BACK 區間右端最大者）。"""
    R, t0 = Wb0[:3, :3], Wb0[:3, 3]
    boxes = _box_objs(obst)
    k, last = 0, None
    while True:
        d = d_c + k * SCAN_STEP
        if d > S_BACK:
            return None, last, k
        t = t0 + d * w; po = fcl.CollisionObject(C0["all_fcl"], fcl.Transform(R, t)); hit = None
        for l, bo, r, cw in boxes:
            tm["dist_B"] = tm.get("dist_B", 0) + 1
            if fcl.distance(po, bo, fcl.DistanceRequest(), fcl.DistanceResult()) < r or _center_in_pieces(C0, R, t, cw):
                hit = l; break
        if hit is None:
            return d, last, k + 1
        last = hit; k += 1


def _inside(m, Wb, P, tol=1e-9):
    """P（世界座標點）是否在凸塊 m（底座座標，經 Wb 到世界）內（含邊界 tol）。先用凸塊外框剔除再逐面判斷。"""
    Vw = np.asarray(m.vertices, float) @ Wb[:3, :3].T + Wb[:3, 3]
    out = np.zeros(len(P), bool)
    cand = np.where(np.all((P >= Vw.min(0) - tol) & (P <= Vw.max(0) + tol), 1))[0]
    if len(cand):
        n = np.asarray(m.face_normals, float) @ Wb[:3, :3].T; p0 = Vw[np.asarray(m.faces)[:, 0]]
        out[cand] = (np.einsum("pfj,fj->pf", P[cand][:, None, :] - p0[None], n) <= tol).all(1)
    return out


def _piece_tris(m, Wb, mesh, hull_obj, tm):
    """與凸塊有交集的 hull 三角形索引：fcl 回報與凸塊表面相交的三角形 ∪ 有頂點落在凸塊內的三角形（整個在凸塊內者）。"""
    req = fcl.CollisionRequest(num_max_contacts=NMAXC, enable_contact=True); res = fcl.CollisionResult()
    fcl.collide(_piece_obj(m, Wb), hull_obj, req, res); tm["fcl_E"] = tm.get("fcl_E", 0) + 1
    if len(res.contacts) >= NMAXC:
        raise RuntimeError("fcl 接觸數達上限，三角形可能漏列")
    F = np.asarray(mesh.faces); vin = _inside(m, Wb, np.asarray(mesh.vertices, float))
    return np.union1d(np.array([c.b2 for c in res.contacts], int), np.where(vin[F].any(1))[0])


def _pad_fast(H, Wb, mesh, hull_obj, pad, C0, tm):
    """指墊第一次接觸角（E）：凸塊（_setup 的 K=7 段，包住 0→0.7 掃過空間，V2）依角度順序；第 j 段先找與它有交集的 hull 三角形，
    只對這些三角形精確解，根限 (0, q1_j]。有根 → 即答案；無 → 下一段。
    不漏的理由：前面各段沒有任何 hull 三角形相交、也沒有 hull 頂點在內（hull 不整個在段內），指墊在 q=0 在 hull 外（A 保證），
    故 q < q0_j 不碰；若真實第一次接觸 q* ∈ [q0_j, q1_j]，接觸點同時在指墊（⊂ 第 j 段）與某三角形 T 上 → T 與第 j 段有交集 → T 在子集內。
    子集頂點依原索引遞增重編號（邊方向、特徵對與完整版相同）。"""
    import trimesh
    X, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    coef = GK.motion_coef(Wb, pad, H.geoms[pad][1])
    for q0, q1, m in C0["pieces"][pad]:
        sel = _piece_tris(m, Wb, mesh, hull_obj, tm)
        if not len(sel):
            continue
        used = np.unique(F[sel]); sub = trimesh.Trimesh(X[used], np.searchsorted(used, F[sel]), process=False)
        tm["exact_E"] = tm.get("exact_E", 0) + 1; tm["tris_E"] = tm.get("tris_E", 0) + len(sel)
        q, t, st = CF.first_contact(coef, H.geoms[pad][2], sub, q1)
        tm["pairs_E"] = tm.get("pairs_E", 0) + sum(st[k_][0] for k_ in ("VF", "FV", "EE"))
        if np.isfinite(q):
            return q, t
    return np.inf, None


def _nonpad_fast(H, Wb, mesh, hull_obj, links, qmax, C0, tm):
    """非指墊 link 在 [0, qmax]（qmax＝該側指墊接觸角）：先把掃過空間切 ceil(qmax/SEG_W) 段凸塊（包住真實掃過空間），
    整段一次用 fcl 對 hull 查；全部不碰 → 該 link 在 [0, qmax] 不碰（inf）；有碰 → 精確解（first_contact，根限 (0, qmax]）。
    fcl 只回報穿過表面的相交；link 在 q=0 在 hull 外，第一個與 hull 有交集的凸塊必穿過表面或整個包住 hull；
    後者另查 hull 一個頂點是否在凸塊內（2026-11-20 補，原只查 fcl）。"""
    out = {}; nk = max(1, int(np.ceil(qmax / SEG_W - 1e-12))); X0 = np.asarray(mesh.vertices[:1], float)
    for L in links:
        hitp = False
        for _, _, m in CF.swept_pieces(C0["coefB"][L], H.geoms[L][2], qmax, nk):
            tm["fcl_G"] = tm.get("fcl_G", 0) + 1
            if fcl.collide(_piece_obj(m, Wb), hull_obj, fcl.CollisionRequest(), fcl.CollisionResult()) or _inside(m, Wb, X0)[0]:
                hitp = True; break
        if not hitp:
            out[L] = (np.inf, None); continue
        tm["exact_G"] = tm.get("exact_G", 0) + 1
        q, t, st = CF.first_contact(GK.motion_coef(Wb, L, H.geoms[L][1]), H.geoms[L][2], mesh, qmax)
        tm["pairs_G"] = tm.get("pairs_G", 0) + sum(st[k_][0] for k_ in ("VF", "FV", "EE"))
        out[L] = (q, t)
    return out


def _E_G(H, c, w, u, k, d, mesh, hull_obj, sl, relB, tm, C0=None):
    g = np.asarray(c, float) + d * w
    Wb = S1.tcp_frame(g, u, k) @ H.Gr.X @ relB
    pads = {1: H.pf.name_plus, -1: H.pf.name_minus}
    t0 = time.perf_counter(); ne = [0]
    if E_MODE == "full":
        fq = {s: _contacts(H, Wb, mesh, [pads[s]], ne)[pads[s]][0] for s in (1, -1)}
    else:
        fq = {s: _pad_fast(H, Wb, mesh, hull_obj, pads[s], C0, tm)[0] for s in (1, -1)}
    t1 = time.perf_counter(); ng = [0]
    if G_MODE == "full":
        nonpad = {s: _contacts(H, Wb, mesh, sl[s], ng) for s in (1, -1)}
    else:
        nonpad = {s: (_nonpad_fast(H, Wb, mesh, hull_obj, sl[s], fq[s], C0, tm) if np.isfinite(fq[s]) else {}) for s in (1, -1)}
    st = Ff.hit(H.geoms, Ff.STATIC, H.world(g, u, k, 0.0), hull_obj)
    t2 = time.perf_counter()
    tm["t_E"] = tm.get("t_E", 0) + t1 - t0; tm["t_G"] = tm.get("t_G", 0) + t2 - t1
    tm["pairs_E"] = tm.get("pairs_E", 0) + ne[0]; tm["pairs_G"] = tm.get("pairs_G", 0) + ng[0]
    tm["G_mode"] = G_MODE; tm["E_mode"] = E_MODE
    first = None
    for s in (1, -1):
        for L, (q, _) in nonpad[s].items():
            if np.isfinite(fq[s]) and q <= fq[s] and (first is None or q < first[1]):
                first = [L, round(float(q), 6)]
    if st:
        first = [st, 0.0]
    return g, fq, first


def geometry_cf(S, H, x, present, supports, c, u, k, mesh, hull_obj, sl):
    """計時欄位（2026-11-20 加，只記錄不影響判定）：t_setup（首次）、t_A、t_B、t_E、t_G、t_Gback、pairs_E、pairs_G（特徵對數）。"""
    tm = {}; ts = time.perf_counter(); first_call = id(H) not in _C
    C0 = _setup(H)
    if first_call:
        tm["t_setup"] = time.perf_counter() - ts
    r = _geometry_cf(S, H, x, present, supports, c, u, k, mesh, hull_obj, sl, C0, tm)
    r["timing"] = {k_: round(v, 4) if isinstance(v, float) else v for k_, v in tm.items()}
    r["timing"]["t_total"] = round(time.perf_counter() - ts, 4)
    _TIMES.append(dict(u=np.asarray(u, float).round(6).tolist(), k=np.asarray(k, float).round(6).tolist(), gate=r["gate"], timing=r["timing"]))
    return r


def _geometry_cf(S, H, x, present, supports, c, u, k, mesh, hull_obj, sl, C0, tm):
    ta = time.perf_counter()
    oid = f"O{x}"; w = -np.asarray(u, float)
    T0 = S1.tcp_frame(c, u, k) @ H.Gr.X; Wb0 = T0 @ C0["relB"]
    tgt = [(oid, OFF.box_w(S, oid), 0.0)]
    sup = [(f"O{z}", OFF.box_w(S, f"O{z}"), GLA.R_CLEAR) for z in supports]
    oth = [(f"O{z}", OFF.box_w(S, f"O{z}"), GLA.R_) for z in present if z != x and z not in supports]
    tab = [("table", GLA.TABLE_BOX, GLA.R_CLEAR)]
    # A（exact 同 grasp_lazy_approach；scan 見 _A_scan）
    hb = OFF.hand_body(T0, 0.0, Ff.GRIP_ALL); tm["A_mode"] = A_MODE; _io = {}

    def get_Io():                       # A 的精確區間：exact 模式本來就算；scan 模式只在 B exact／比對、G 後退需要時才算
        if "Io" not in _io:
            _io["Io"] = GLA._I(hb, w, tgt + sup + oth + tab)
        return _io["Io"]
    if A_MODE == "exact":
        gA, d_c, by_c, objsA = _A_exact(*get_Io())
    else:
        gA, d_c, by_c, objsA = _A_scan(hb, w, tgt + sup + oth + tab, tm)
        if A_COMPARE:
            tx = time.perf_counter(); Io_, lx = get_Io(); gx, dx, byx, ox = _A_exact(Io_, lx)
            tm["t_A_exact"] = time.perf_counter() - tx; tm["d_c_exact"] = dx; tm["d_c_scan"] = d_c; tm["gate_A_exact"] = gx
            if gx != gA or (gA == "approach_start_collision" and ox != objsA):
                raise RuntimeError(f"A 關卡不同：scan {gA} {objsA}／exact {gx} {ox}")
            if gA is None:
                if d_c < dx - 1e-9:
                    raise RuntimeError(f"A scan d_c {d_c} 比 exact {dx} 深（漏掉碰撞）")
                if d_c - dx > SCAN_STEP + PD.EPS_D + 1e-6:
                    raise RuntimeError(f"A scan d_c {d_c} 比 exact {dx} 淺超過一格")
    if gA == "approach_start_collision":
        return dict(gate=gA, objs=objsA)
    if gA == "no_contact":
        return dict(gate=gA)
    tm["t_A"] = time.perf_counter() - ta - tm.get("t_A_exact", 0); tb = time.perf_counter()
    # B（凸塊）
    tm["B_mode"] = B_MODE
    exact_I = lambda: GLA._I(_moved(C0["all"], Wb0), w, sup + oth + tab)
    if B_MODE == "exact":
        Ip, lp = exact_I(); Io, lo_ = get_Io()
        Iall, lall = np.concatenate([Io, Ip]), lo_ + lp
        d_b, who = PD.min_clear(Iall, d_c)
        by_b = None if who is None else lall[who]
        tm["t_B"] = time.perf_counter() - tb
    else:
        d_b, by_b, tm["steps_B"] = _B_scan(C0, Wb0, w, sup + oth + tab, d_c, tm)
        tm["t_B"] = time.perf_counter() - tb; Iall = None
        if B_COMPARE:
            tx = time.perf_counter(); Ip, lp = exact_I(); Ix = np.concatenate([get_Io()[0], Ip]); dx, _ = PD.min_clear(Ix, d_c)
            tm["t_B_exact"] = time.perf_counter() - tx; tm["d_b_exact"] = dx; tm["d_b_scan"] = d_b
            if d_b is not None:
                if dx is None or d_b < dx - 1e-9:
                    raise RuntimeError(f"scan d_b {d_b} < exact {dx}")
                if ((Ix[:, 0] + 1e-6 < d_b) & (d_b < Ix[:, 1] - 1e-6)).any():
                    raise RuntimeError(f"scan d_b {d_b} 落在 exact 禁止區間內")
            elif dx is not None and dx <= S_BACK - SCAN_STEP:
                raise RuntimeError(f"scan 無解但 exact d_b={dx}")
    base = dict(d_contact=d_c, contact_by=by_c)
    if d_b is None or d_b > S_BACK:
        return dict(base, gate="close_backoff_exceeded", objs=[] if by_b is None else [by_b])
    base.update(d_backoff=d_b, backoff_by=by_b)
    # E＋G
    g, fq, first = _E_G(H, c, w, u, k, d_b, mesh, hull_obj, sl, C0["relB"], tm, C0)
    if not (np.isfinite(fq[1]) and np.isfinite(fq[-1])):
        return dict(base, gate="no_contact_angle", d_final=d_b, g_steps=0, g_first_hit=None)
    d, n_g = d_b, 0
    if first is not None:
        tgb = time.perf_counter()
        if Iall is None:                     # scan 模式：G 後退沿用 §4 b（需要 B 的精確區間），只在 G 觸發時算
            Ip, _ = exact_I(); Iall = np.concatenate([get_Io()[0], Ip])
        Ig, lg = GLA._I(_moved(C0["non"], Wb0), w, tgt)
        d, who = PD.min_clear(np.concatenate([Iall, Ig]), d_b); n_g = 1
        if d is None or d > S_BACK:
            return dict(base, gate="nonpad_backoff_exceeded", g_steps=n_g, g_first_hit=first)
        tm["t_Gback"] = time.perf_counter() - tgb
        g, fq, again = _E_G(H, c, w, u, k, d, mesh, hull_obj, sl, C0["relB"], tm, C0)
        if again is not None and np.isfinite(fq[1]) and np.isfinite(fq[-1]):
            raise RuntimeError(f"G 後退後仍先碰：{again}（違反 hull⊂方塊 的構造）")
        if not (np.isfinite(fq[1]) and np.isfinite(fq[-1])):
            return dict(base, gate="no_contact_angle", d_final=d, g_steps=n_g, g_first_hit=first)
    base.update(d_final=d, g_steps=n_g, g_first_hit=first, grasp_point=g, f_plus=fq[1], f_minus=fq[-1], q_c=min(fq[1], fq[-1]))
    return dict(base, gate=None, between_finger=None)


GLA.geometry = geometry_cf
if GLA.geometry is not geometry_cf:
    raise RuntimeError("替換失敗")
