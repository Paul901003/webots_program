#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_g17f.py — g17f 夾取（使用者 2026-11-09：夾取姿態用 bbox 與夾爪網格**直接算**，要沒有碰撞；不用 MoveIt 試、不後退重跑）。
grasp_g17.py / grasp_g17e.py 不改（沿用 g17e 的 BBox、pad_poly、plan_pose 面積規則求 s0）。

一、夾取姿態（純計算：FK 位姿＋nodup URDF 碰撞網格；不經 MoveIt）。每個候選（OBB 兩軸 × θ 90/75/60/45 × h±）× 閉合方向 ±a：
  s0＝g17e 面積規則深度（面積最大、中點最靠近質心）。下列三者互相依賴，固定點反覆到 |Δs|,|Δdz| < 1e-4 m、|Δfc| < 5e-4 rad（最多 40 次，不收斂 raise）：
  ① 合爪角 fc：指墊範圍（u、w 方向）內原始網格（4 平面切，精確）沿 k 兩側最遠距離 d+、d−；
     PadFaces 表（FK 每 0.001 rad，兩片指墊內側面沿 k 相對 TCP 位置，單調）反查兩側各自接觸角，取小者＝fc、該側指墊先碰（差 < 1e-3 rad 記兩邊）。
  ② 最深不碰深度 s_max：手部零件（夾爪各 link 除兩指墊、wrist_3、camera）沿 u 平移碰到 bbox 的距離，封閉式（sweep_t）：
     頂點→盒子 slab 射線、盒子 8 角點→手部三角形（Möller–Trumbore）、手部邊×盒子 12 邊（3×3 Cramer），取最小；
     合爪角 0…fcb 每 0.005 rad 各算一次取最小（fcb＝指墊碰到 bbox 側面的角度，同 PadFaces 反查；之後到 fc 指墊才進入 bbox 範圍）。
     s＝min(s0, s_max)。
  ③ 上抬 dz：張爪與合爪 fc 指墊最低點 ≥ 支撐面（無則桌面）＋5 mm，差多少抬多少。
  之後：指墊最低點 > 物體頂−1 cm → no_grasp_height；面積 0 → no_overlap；
  檢查（非搜尋）：合爪 0…fc 每 0.005 rad 手部不碰原始網格（否則 non_pad_contact）、夾爪全部 link 不碰桌面/其他物體（否則 collision）。
  合格者依面積 A 由大到小排序（同面積照原順序）。
  驗證：experiments/g17_t2_pilot_20261108/g17f_pose_check.py（44 題 1087 個限深候選，s−0.5 mm fcl 不碰、s+0.5 mm 碰，全通過）。
二、手臂（每個合格姿態依序）：
  IK（stage1c_moveit.ik_all，同 g17）；每個解：手臂 link（base_link_inertia…wrist_2）FK＋碰撞網格在 finger 0 與 fc 不碰桌面
  （SRDF 允許的 base_link_inertia/shoulder_link 除外）與所有物體（fcl），否則 collision。
  路徑（MoveIt，同 g17）：預備點 IK、RRT 到預備點、直線下探、attach（fc）、直線抬起。第一個通過者為夾法。
  對照記錄（不影響判定）：選中夾法在 q_grasp 用 MoveIt 檢查 finger 0 與 fc−0.002 是否有碰撞（moveit_check），比對本檔計算與 MoveIt 是否一致。
回傳格式同 grasp_g17e.grasp_e；chosen 另加 depth_plan、depth_limited、limit_f、moveit_check。
使用：import 後 patch()（grasp_g17.grasp ← grasp_f）。
"""
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import fcl
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_g17 as G17                        # noqa: E402
import grasp_g17e as E                         # noqa: E402

GG, B, C, S1 = G17.GG, G17.B, G17.C, G17.S1
XACRO = Path(__file__).resolve().parents[1] / "moveit" / "ur5e_2f140_camfix_nodup.urdf.xacro"
PKG = {"ur_description": "/opt/ros/jazzy/share/ur_description",
       "robotiq_description": "/home/cho/webots_program/ros2_ws/install/robotiq_description/share/robotiq_description",
       "ur5e_2f140_planning": "/home/cho/webots_program/ros2_ws/install/ur5e_2f140_planning/share/ur5e_2f140_planning"}
PADS = [F.PAD_L, F.PAD_R]
HAND = [l for l in F.GRIPPER_LINKS if l not in PADS] + ["wrist_3_link", "camera_link"]   # 隨 TCP 移動、非指墊
GRIP_ALL = HAND + PADS
ARM = ["base_link_inertia", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link"]
TABLE_OK = {"base_link_inertia", "shoulder_link"}                  # SRDF disable_collisions 與 table_link
DEPTH_TOL, BISECT_TOL = 5e-4, 1e-3


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def load_geoms():
    """nodup URDF（與 MoveIt 同一份）每個 link 的碰撞幾何 → {link: (fcl geom, 4×4 collision origin)}。"""
    cmd = f"source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash && xacro {XACRO}"
    root = ET.fromstring(subprocess.run(["bash", "-c", cmd], check=True, capture_output=True, text=True).stdout)
    out = {}
    for l in root.findall("link"):
        cs = l.findall("collision")
        if not cs:
            continue
        if len(cs) != 1:
            raise RuntimeError(f"{l.get('name')} 有 {len(cs)} 個 collision")
        c = cs[0]; g = c.find("geometry")[0]; o = c.find("origin")
        T = np.eye(4)
        if o is not None:
            T[:3, :3] = _rpy(*map(float, o.get("rpy", "0 0 0").split())); T[:3, 3] = list(map(float, o.get("xyz", "0 0 0").split()))
        if g.tag == "box":
            geom = fcl.Box(*map(float, g.get("size").split())); m = trimesh.creation.box(list(map(float, g.get("size").split())))
        elif g.tag == "mesh":
            if g.get("scale"):
                raise RuntimeError(f"{l.get('name')} mesh 有 scale")
            fn = g.get("filename"); pk, rel = fn[len("package://"):].split("/", 1)
            m = trimesh.load(os.path.join(PKG[pk], rel), force="mesh")
            geom = fcl.BVHModel(); geom.beginModel(len(m.vertices), len(m.faces))
            geom.addSubModel(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32)); geom.endModel()
        else:
            raise RuntimeError(f"未支援幾何 {g.tag}")
        out[l.get("name")] = (geom, T, m)
    for n in GRIP_ALL + ARM:
        if n not in out:
            raise RuntimeError(f"URDF 缺 {n} 碰撞幾何")
    return out


def mesh_obj(m):
    g = fcl.BVHModel(); g.beginModel(len(m.vertices), len(m.faces))
    g.addSubModel(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32)); g.endModel()
    return fcl.CollisionObject(g, fcl.Transform())


def box_obj(bb):
    ext = bb.hi - bb.lo; R = bb.ax.T
    return fcl.CollisionObject(fcl.Box(*ext), fcl.Transform(R, R @ ((bb.lo + bb.hi) / 2)))


def table_obj():
    return fcl.CollisionObject(fcl.Box(3.0, 3.0, 0.1), fcl.Transform(np.eye(3), np.asarray(C.BASE, float) + [0, 0, -0.05]))


def hit(geoms, links, Tw, obj):
    """links 在世界位姿 Tw[link]（link frame）下是否與 obj 相交；回傳第一個相交 link 或 None。"""
    for n in links:
        g, To = geoms[n][:2]; T = Tw[n] @ To
        if fcl.collide(fcl.CollisionObject(g, fcl.Transform(T[:3, :3], T[:3, 3])), obj, fcl.CollisionRequest(), fcl.CollisionResult()):
            return n
    return None


class PadFaces:
    """兩片指墊內側面沿閉合軸 k 相對 TCP 的位置 vs finger（FK，每 0.001 rad 一格，線性內插反查）。
    plus(f) > 0：k 正側那片的內側面；minus(f) < 0：k 負側那片。兩者隨 f 單調往 0 靠。"""

    def __init__(self, Gr):
        fs = np.r_[np.arange(0.0, F.FINGER_MAX, 1e-3), F.FINGER_MAX]
        g = np.zeros(3); u0 = np.array([0, 0, -1.0]); k0 = np.array([1.0, 0, 0])
        pl, mi, which = [], [], None
        for f in fs:
            P = Gr.pads_world(g, u0, k0, f)
            ck = [float(P[i][:3, 3] @ k0) for i in range(2)]
            ip = int(np.argmax(ck)); im = 1 - ip
            if which is None:
                which = ip
            elif which != ip:
                raise RuntimeError("指墊左右在合爪過程中交換")
            pl.append(ck[ip] - F.PAD_T / 2); mi.append(ck[im] + F.PAD_T / 2)
        self.f, self.plus, self.minus = fs, np.array(pl), np.array(mi)
        self.name_plus, self.name_minus = PADS[which], PADS[1 - which]
        if np.any(np.diff(self.plus) > 0) or np.any(np.diff(self.minus) < 0):
            raise RuntimeError("指墊內側面位置對 finger 非單調")

    def angle(self, d_plus, d_minus):
        """k 正側物體最遠 d_plus（>0）、負側 d_minus（<0）→ (fc, 先碰的指墊清單)。超出張開範圍 → None。"""
        if d_plus > self.plus[0] or d_minus < self.minus[0]:
            return None
        fp = float(np.interp(-d_plus, -self.plus, self.f)) if d_plus > self.plus[-1] else F.FINGER_MAX
        fm = float(np.interp(d_minus, self.minus, self.f)) if d_minus < self.minus[-1] else F.FINGER_MAX
        if abs(fp - fm) < 1e-3:
            return min(fp, fm), [self.name_plus, self.name_minus]
        return (fp, [self.name_plus]) if fp < fm else (fm, [self.name_minus])


class Hand:
    """手部 link 相對 tool0 的位姿（FK，HOME 姿態算，與手臂姿態無關）；快取每個 finger 角。"""

    def __init__(self, S, Gr, geoms):
        self.S, self.Gr, self.geoms, self._c = S, Gr, geoms, {}

    def rel(self, f):
        key = round(float(f), 6)
        if key not in self._c:
            p = self.S.fk(S1.HOME_DEG, key, ["tool0"] + GRIP_ALL)
            Ti = np.linalg.inv(G17._mat(np.array(p["tool0"])))
            self._c[key] = {n: Ti @ G17._mat(np.array(p[n])) for n in GRIP_ALL}
        return self._c[key]

    def world(self, g, u, k, f):
        T0 = S1.tcp_frame(g, u, k) @ self.Gr.X                       # tool0 世界位姿（同 Gripper.pads_world）
        return {n: T0 @ R for n, R in self.rel(f).items()}


def fgrid(f_end):
    return [float(f) for f in np.arange(0.0, f_end, G17.CLOSE_STEP)] + [float(f_end)]


def lift(Gr, e, u, a, s, Dl, fc, floor, top):
    """深度 s 的夾取點（含上抬）；指墊高過物體頂−MIN_OVERLAP → None（no_grasp_height）。"""
    dlt = 0.0
    while True:
        g = e + (s - Dl) * u + np.array([0, 0, dlt])
        zmin = min(float(Gr.corners(g, u, a, 0.0)[:, 2].min()), float(Gr.corners(g, u, a, fc)[:, 2].min()))
        if zmin > top - GG.MIN_OVERLAP:
            return None
        if zmin >= floor + GG.TABLE_CLEAR:
            return g, dlt
        dlt += GG.D_STEP


F_STEP = 0.005                                  # 合爪過程取角間隔（rad）
S_BACK = 0.30                                   # 平移起點：比 s0 淺 30 cm（此處須與 bbox 不相交，否則 raise）
CONV_TOL, CONV_TOL_F, CONV_IT = 1e-4, 5e-4, 40   # s、dz 0.1 mm；fc 5e-4 rad（指墊位移約 0.03 mm）；2026-11-09 stkb3_0017 O1 8 輪未收斂（單調、比值約 0.8）


def _edges(m):
    return np.asarray(m.edges_unique, int)


def _cross(a, b):
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def _dot(a, b):
    return (a * b).sum(-1)


def sweep_t(Vw, Ew, Tw_tris, u, bb):
    """手部（世界座標頂點 Vw、邊 Ew=(N,2,3)、三角形 Tw_tris=(M,3,3)）沿 u 平移，第一次碰到 bbox 的平移量 t ≥ 0（封閉式）：
    ① 頂點→盒子（slab 射線）② 盒子 8 角點沿 −u→手部三角形（Möller–Trumbore）③ 手部邊×盒子 12 邊（沿 u 平移相交，3×3 Cramer）。無交 → inf。"""
    ax, lo, hi = bb.ax, bb.lo, bb.hi
    P = Vw @ ax.T; d = ax @ u
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - P) / d; t2 = (hi - P) / d
    par = np.abs(d) < 1e-12                                            # 平移方向與該軸平行：頂點在該軸範圍外 → 永遠碰不到
    never = np.zeros(len(P), bool)
    if par.any():
        inside = (P[:, par] >= lo[par]) & (P[:, par] <= hi[par])
        never = ~inside.all(axis=1)
        t1[:, par] = -np.inf; t2[:, par] = np.inf
    tmin = np.max(np.minimum(t1, t2), axis=1); tmax = np.min(np.maximum(t1, t2), axis=1)
    ok = (tmin <= tmax) & (tmax >= 0) & ~never
    if np.any(ok & (tmin < 0)):
        raise RuntimeError("平移起點手部頂點已在 bbox 內")
    best = float(tmin[ok].min()) if ok.any() else np.inf
    cz = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    Cw = cz @ ax
    BE = np.array([[Cw[i], Cw[j]] for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1])
    # ② 角點 c − t u = A + β e1 + γ e2（8 角點 × M 三角形一次算）
    A = Tw_tris[:, 0]; e1 = Tw_tris[:, 1] - A; e2 = Tw_tris[:, 2] - A; dr = -u
    h = _cross(np.broadcast_to(dr, e2.shape), e2); det = _dot(e1, h)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / det
        S_ = Cw[:, None, :] - A[None]                                   # (8,M,3)
        be = inv * _dot(S_, h[None]); q = _cross(S_, np.broadcast_to(e1, S_.shape))
        ga = inv * (q @ dr); tt = inv * _dot(np.broadcast_to(e2, S_.shape), q)
    m = (np.abs(det)[None] > 1e-15) & (be >= 0) & (ga >= 0) & (be + ga <= 1) & (tt >= 0)
    if m.any():
        best = min(best, float(tt[m].min()))
    # ③ 邊×邊（N 手部邊 × 12 盒邊一次算）：P0 + α dP + t u = Q0 + β dQ
    P0 = Ew[:, 0][:, None]; dP = (Ew[:, 1] - Ew[:, 0])[:, None]         # (N,1,3)
    Q0 = BE[:, 0][None]; b = -(BE[:, 1] - BE[:, 0])[None]               # (1,12,3)
    U = np.broadcast_to(u, (1, 1, 3))
    bc = _cross(b, U); r = Q0 - P0                                      # (1,12,3), (N,12,3)
    with np.errstate(divide="ignore", invalid="ignore"):
        det = _dot(dP, bc)
        al = _dot(r, bc) / det
        be = _dot(dP, _cross(r, np.broadcast_to(U, r.shape))) / det
        tt = _dot(dP, _cross(np.broadcast_to(b, r.shape), r)) / det
    m = (np.abs(det) > 1e-15) & (al >= 0) & (al <= 1) & (be >= 0) & (be <= 1) & (tt >= 0)
    if m.any():
        best = min(best, float(tt[m].min()))
    return best


STATIC = ["robotiq_140_base_link", "wrist_3_link", "camera_link"]       # 不隨 finger 動


class HandMesh:
    """手部 link 碰撞網格（link frame，已含 URDF collision origin）＋邊；世界位姿用 Hand.world。"""

    def __init__(self, H):
        self.H, self.m = H, {}
        for n in HAND:
            _, To, m = H.geoms[n]
            v = np.c_[np.asarray(m.vertices, float), np.ones(len(m.vertices))] @ To.T
            self.m[n] = (v, np.asarray(m.faces, int), _edges(m))

    def world(self, g, u, k, f, links=None):
        Tw = self.H.world(g, u, k, f)
        V, E_, Tr = [], [], []
        for n, (v, fa, ed) in self.m.items():
            if links is not None and n not in links:
                continue
            w = (v @ Tw[n].T)[:, :3]
            V.append(w); E_.append(w[ed]); Tr.append(w[fa])
        return np.concatenate(V), np.concatenate(E_), np.concatenate(Tr)


class DepthCache:
    """同一候選（u,k,e）下，基準點 b＝e＋dz·z−S_BACK·u 處各 finger 角的平移量 t_b(f)（封閉式，sweep_t）。
    夾取點 g_of(s)＝e＋(s−Δ)u＋dz·z 只差沿 u 平移 → s_max(f)＝t_b(f)＋Δ−S_BACK，Δ 改變不必重算；dz 改變才重算。"""

    def __init__(self, HM, e, u, k, bb):
        self.HM, self.e, self.u, self.k, self.bb, self.t = HM, e, u, k, bb, {}

    def tb(self, dz, f):
        key = (round(dz, 9), "static" if f is None else round(f, 9))
        if key not in self.t:
            b = self.e + np.array([0, 0, dz]) - S_BACK * self.u
            links = STATIC if f is None else [n for n in HAND if n not in STATIC]
            self.t[key] = sweep_t(*self.HM.world(b, self.u, self.k, 0.0 if f is None else f, links), self.u, self.bb)
        return self.t[key]

    def s_max(self, dz, Dl, fs):
        best, f_at = self.tb(dz, None), "static"
        for f in fs:
            t = self.tb(dz, f)
            if t < best:
                best, f_at = t, f
        return best + Dl - S_BACK, f_at


def real_close(Gr, mesh, g, u, k, f_prev):
    """指墊範圍（f_prev 時兩指墊角點沿 u、w 的範圍）內原始網格沿 k 相對 g 的最遠距離 → 需要的指墊間距 gap＝2·max|d|、先碰那邊。
    網格用 4 個平面切（精確，含切口頂點）。指墊範圍內無網格 → None。"""
    w = np.cross(u, k); w /= np.linalg.norm(w)
    Cn = Gr.corners(g, u, k, f_prev) - g
    m = mesh
    for n_, lo_, hi_ in ((u, (Cn @ u).min(), (Cn @ u).max()), (w, (Cn @ w).min(), (Cn @ w).max())):
        for sg, off in ((1, lo_), (-1, -hi_)):
            m = m.slice_plane(g + sg * off * n_, sg * n_)
            if m is None or len(m.vertices) == 0:
                return None
    dk = (np.asarray(m.vertices) - g) @ k
    return float(dk.min()), float(dk.max())


def lift_exact(Gr, g, u, a, fc, floor):
    """張爪與合爪 fc 指墊最低點 ≥ floor＋TABLE_CLEAR 需要的上抬量（封閉式：差多少抬多少）。"""
    zmin = min(float(Gr.corners(g, u, a, 0.0)[:, 2].min()), float(Gr.corners(g, u, a, fc)[:, 2].min()))
    return max(0.0, floor + GG.TABLE_CLEAR - zmin)


def pose_f(H, P, cd, k, c, bb, mesh, tgt, scene, floor, top):
    """一、純計算夾取姿態（不試錯）：
    深度 s＝min(s0, 手部在合爪 0…fc 都不碰 bbox 的最深 s_max)；fc＝指墊範圍內原始網格最遠側距離換算的合爪角；
    上抬＝差多少抬多少；三者互相依賴，固定點反覆（容差見 CONV_*，不收斂 raise）。"""
    Gr = H.Gr
    u, a = np.asarray(cd["u"], float), np.asarray(cd["a"], float)
    e, s0 = P["e"], P["s"]
    DC = DepthCache(H.hm, e, u, k, bb)
    s, fc, dz = s0, P["fc_bbox"], 0.0
    hist = []
    for it in range(CONV_IT):
        Dl = Gr.shift(fc, u, a)
        g_of = lambda s_, Dl=Dl, dz=dz: e + (s_ - Dl) * u + np.array([0, 0, dz])
        rc = real_close(Gr, mesh, g_of(s), u, k, fc)
        if rc is None:
            return dict(gate="no_contact", depth_plan=s0, depth=s)
        dmin, dmax = rc
        ang = H.pf.angle(dmax, dmin)
        if ang is None:
            return dict(gate="too_wide_at_pads", depth_plan=s0, depth=s, dmin=dmin, dmax=dmax)
        fc_new, side_pad = ang
        Dl = Gr.shift(fc_new, u, a)
        g_of = lambda s_, Dl=Dl, dz=dz: e + (s_ - Dl) * u + np.array([0, 0, dz])
        # bbox 只管到「指墊碰到 bbox 側面」的角度（bbox 兩側相對夾取點沿 k 的距離，用同一張指墊表反查）；之後到 fc 由原始網格檢查
        ia = int(np.argmax(np.abs(bb.ax[:2] @ a))); sk = float(np.sign(bb.ax[ia] @ k)); ga = float(bb.ax[ia] @ g_of(s))
        bp, bm = sorted([sk * (bb.hi[ia] - ga), sk * (bb.lo[ia] - ga)], reverse=True)
        angb = H.pf.angle(bp, bm)
        fcb = 0.0 if angb is None else angb[0]
        s_max, f_lim = DC.s_max(dz, Dl, fgrid_f(min(fcb, fc_new)))
        s_new = min(s0, s_max)
        dz_new = dz + lift_exact(Gr, g_of(s_new), u, a, fc_new, floor)
        done = abs(s_new - s) < CONV_TOL and abs(fc_new - fc) < CONV_TOL_F and abs(dz_new - dz) < CONV_TOL
        s, fc, dz = s_new, fc_new, dz_new
        hist.append((round(s, 5), round(fc, 5), round(dz, 5), f_lim))
        if done:
            break
    else:
        raise RuntimeError(f"夾取姿態固定點未收斂（{cd['axis']} θ{cd['theta']} h{cd['h_sign']}；(s, fc, dz, 限制角) 各輪 {hist}）")
    g = e + (s - Gr.shift(fc, u, a)) * u + np.array([0, 0, dz])
    A = float(P["_area"](s, dz))
    base = dict(depth=s, depth_plan=s0, depth_limited=bool(s < s0 - 1e-9), depth_max=s_max, limit_f=f_lim, delta=dz, area=A,
                grasp_point=g, dmin=dmin, dmax=dmax, iters=it + 1)
    zmin = min(float(Gr.corners(g, u, a, 0.0)[:, 2].min()), float(Gr.corners(g, u, a, fc)[:, 2].min()))
    if zmin > top - GG.MIN_OVERLAP:
        return dict(base, gate="no_grasp_height")
    if A <= 1e-9:
        return dict(base, gate="no_overlap")
    # 檢查（非搜尋）：合爪 0…fc 手部不碰原始網格、夾爪全部 link 不碰桌面／其他物體
    for f in fgrid_f(fc):
        W = H.world(g, u, k, f)
        n = hit(H.geoms, HAND, W, tgt)
        if n:
            return dict(base, gate="non_pad_contact", links=[n], finger=f)
        for name, ob in scene:
            n = hit(H.geoms, GRIP_ALL, W, ob)
            if n:
                return dict(base, gate="collision", objs=[name], link=n, finger=f)
    return dict(base, gate=None, close_finger=fc, contact_finger=fc, contact_links=side_pad)


def open_gap(H):
    if not hasattr(H, "_open"):
        H._open = F.pad_gap(H.S, S1.HOME_DEG, 0.0)
    return H._open


def fgrid_f(f_end):
    return [float(f) for f in np.arange(0.0, f_end, F_STEP)] + [float(f_end)]


def arm_free(S, geoms, q, fs, scene_all):
    """手臂 link（FK）在 finger fs 與桌面／所有物體不相交；回傳碰到的物體清單。"""
    hits = set()
    for f in fs:
        p = S.fk(q, f, ARM)
        Tw = {}
        for n in ARM:
            T = G17._mat(np.array(p[n])); T[:3, 3] += C.BASE; Tw[n] = T
        for name, ob in scene_all:
            links = [n for n in ARM if not (name == "table" and n in TABLE_OK)]
            if hit(geoms, links, Tw, ob):
                hits.add(name)
    return sorted(hits)


def path_f(S, x, oid, g, p_pre, u, k, e, q_g, q0, fc, supports, objs_all, T):
    """二-6. 路徑（MoveIt，同 g17e.try_ik_e 去掉終點檢查與合爪檢查）。"""
    _rpc = G17._rpc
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
        return False, dict(gate="no_path", stage="cartesian_lift", fraction=up["fraction"])
    return True, dict(gate="ok", q_prep=q_prep, q_grasp=q_end, depth_fk=depth_fk, q_end=up["points"][-1], moveit_check=moveit_check,
                      traj=[dict(kind="rrt", finger=0.0, **G17.seg(pj)), dict(kind="cartesian", finger=0.0, **G17.seg(dn)),
                            dict(kind="gripper", finger_from=0.0, finger_to=fc),
                            dict(kind="cartesian", finger=fc, attached=oid, **G17.seg(up))])


_H = {}


def hand(S, Gr):
    if id(S) not in _H:
        _H.clear(); _H[id(S)] = Hand(S, Gr, load_geoms()); _H[id(S)].hm = HandMesh(_H[id(S)]); _H[id(S)].pf = PadFaces(Gr)
    return _H[id(S)]


def poses(S, Gr, x, present, sg, meshes):
    """一、所有候選 × ±a 的純幾何夾取姿態（不碰 MoveIt 場景）。回傳 (ok 排序後清單, 全部結果, 輔助)。"""
    H = hand(S, Gr)
    supports = [z for z in present if sg["on"][x][z]]
    c = np.array(sg["nodes"][x]["centroid_m"]); mesh = meshes[x]
    cands, _ = GG.candidates(mesh, c)
    bb = E.BBox(mesh); tgt = mesh_obj(mesh)
    scene = [("table", table_obj())] + [(f"O{z}", mesh_obj(meshes[z])) for z in present if z != x]
    floor = max([0.0] + [float(meshes[z].vertices[:, 2].max()) for z in supports])
    top = float(mesh.vertices[:, 2].max())
    allr, good = [], []
    for i, cd in enumerate(cands):
        if "skipped" in cd:
            allr.append(dict(axis=cd["axis"], skipped=cd["skipped"], width=cd["width"])); continue
        P = E.plan_pose(Gr, bb, mesh, cd, c, floor)
        meta = dict(axis=cd["axis"], theta=cd["theta"], h_sign=cd["h_sign"])
        if P["gate"]:
            allr.append(dict(meta, sign=None, gate=P["gate"], ref="support" if supports else "table")); continue
        for sgn in (1, -1):
            k = sgn * np.asarray(cd["a"], float)
            r = pose_f(H, P, cd, k, c, bb, mesh, tgt, scene, floor, top)
            r.update(meta, sign=sgn, P=P, cd=cd, k=k, i=i, ref="support" if supports else "table")
            allr.append(r)
            if r["gate"] is None:
                good.append(r)
    good.sort(key=lambda r: (-r["area"], r["i"], -r["sign"]))
    return good, allr, dict(supports=supports, c=c, scene=scene, tgt=tgt, H=H)


def grasp_f(S, Gr, x, present, sg, meshes, objs_all, q0):
    oid = f"O{x}"
    G17.setup(S, present, objs_all)
    T = dict(plan_joint=[], cartesian=[]); n0 = S.n_checks; t0 = time.perf_counter()
    good, allr, aux = poses(S, Gr, x, present, sg, meshes)
    supports, c, H = aux["supports"], aux["c"], aux["H"]
    scene_all = aux["scene"] + [(oid, aux["tgt"])]
    chosen, tried = None, {}
    try:
        for r in good:
            cd, k, P, g = r["cd"], r["k"], r["P"], r["grasp_point"]
            u = np.asarray(cd["u"], float); e = P["e"]
            p_pre = g - B.APPROACH_D * u
            att = []
            sols = C.ik_all(S1.tcp_frame(g, u, k), q0)
            for q_g in sols:
                objs = arm_free(S, H.geoms, q_g, [0.0, r["close_finger"]], scene_all)
                if objs:
                    att.append(dict(gate="collision", objs=objs)); continue
                ok, rec = path_f(S, x, oid, g, p_pre, u, k, e, q_g, q0, r["close_finger"], supports, objs_all, T)
                att.append({k_: v for k_, v in rec.items() if k_ != "traj"})
                if ok:
                    tip = float((Gr.corners(g, u, k, r["close_finger"]) @ u).max() - c @ u)
                    chosen = dict(axis=r["axis"], theta=r["theta"], h_sign=r["h_sign"], grasp_point=g.tolist(), prep=p_pre.tolist(),
                                  entry=e.tolist(), u=u.tolist(), k=k.tolist(), depth=r["depth"], depth_plan=r["depth_plan"],
                                  depth_limited=r["depth_limited"], limit_f=r["limit_f"], depth_centroid=P["dc"], bbox_len_u=P["L"],
                                  depth_fk=rec["depth_fk"], delta=r["delta"], sign=r["sign"], close_finger=r["close_finger"],
                                  contact_finger=r["contact_finger"], contact_links=r["contact_links"], fc_bbox=P["fc_bbox"],
                                  area=r["area"], area_max=P["area_max"], tip_past_centroid=tip, q_grasp=rec["q_grasp"],
                                  q_end=rec["q_end"], moveit_check=rec["moveit_check"], traj=rec["traj"])
                    break
            tried[(r["i"], r["sign"])] = dict(n_ik=len(sols), attempts=att)
            if chosen:
                break
    finally:
        S.clear()
    res = summarize_rows(allr, tried)
    return dict(graspable=chosen is not None, chosen=chosen, supports=supports, candidates=res,
                summary=None if chosen else G17.summarize(res), n_checks=S.n_checks - n0,
                t_plan_joint=T["plan_joint"], t_cartesian=T["cartesian"], t_total=round(time.perf_counter() - t0, 3))


def summarize_rows(allr, tried):
    """轉成 grasp_llm3.summarize 認得的候選格式（每個 (候選, ±a) 一列）：
    幾何不合格 → gate=failed、attempts=[{gate: no_free_depth/no_overlap/non_pad_contact/no_contact/collision}]；
    合格但 IK 無解 → no_ik；有試 IK → failed（或 ok）＋各 IK 解 attempts；合格但排在選中者之後未試 → untried。"""
    out = []
    for r in allr:
        if "skipped" in r:
            out.append(r); continue
        m = dict(axis=r["axis"], theta=r["theta"], h_sign=r["h_sign"], sign=r.get("sign"))
        if r["gate"] == "no_grasp_height":
            out.append(dict(m, ok=False, gate="no_grasp_height", ref=r["ref"], attempts=[])); continue
        geo = {k_: r[k_] for k_ in ("depth", "depth_plan", "depth_limited", "limit_f", "area", "delta") if k_ in r}
        if r["gate"] is not None:
            a = {k_: r[k_] for k_ in ("objs", "links", "finger", "by", "link") if k_ in r}
            out.append(dict(m, **geo, ok=False, gate="failed", attempts=[dict(gate=r["gate"], **a)])); continue
        t = tried.get((r["i"], r["sign"]))
        if t is None:
            out.append(dict(m, **geo, ok=False, gate="untried", attempts=[])); continue
        if t["n_ik"] == 0:
            out.append(dict(m, **geo, ok=False, gate="no_ik", attempts=[])); continue
        ok = any(a["gate"] == "ok" for a in t["attempts"])
        out.append(dict(m, **geo, ok=ok, gate="ok" if ok else "failed", attempts=t["attempts"]))
    return out


def patch():
    G17.grasp = grasp_f
