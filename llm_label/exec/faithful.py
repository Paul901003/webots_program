"""faithful.py — grasp_gen_v3 / plan_grasp_moveit_v3 共用：moveit_faithful_server 客戶端、場景網格、合爪角、附著物體

使用者 2026-10-21 確認（規格三）：
  物體 = GT 網格（labels/.../actual/annotations.json 擺位，同 grasp_gen 的 mesh）；frame "world" = 手臂底座（頂點減 BASE）。
  合爪角（B）：MoveIt /compute_fk 二分搜尋 finger_joint，使兩指墊內側淨寬 = 物體在夾取軸 a 上的寬度；
    淨寬定義同 Webots 量測：|(p_R − p_L)·z_L| − PAD_T（z_L = 左墊局部 z 軸，PAD_T 0.0075）。
    物體寬度 = 在開爪指墊 z 範圍內取 SLICE_N 個水平截面，截面頂點沿 a 的跨距取最大（最寬處先接觸）。
  附著：目標物網格轉到 tool0 座標（用 MoveIt FK 的 tool0 位姿），touch_links = 夾爪全部連桿。
需在 webots_visual_hull 環境 import（numpy/trimesh）；伺服器為 python3.12 子行程。
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import trimesh

SERVER = Path(__file__).resolve().parent / "moveit_faithful_server.py"
GRIPPER_LINKS = ["robotiq_140_base_link", "left_outer_knuckle", "left_outer_finger", "left_inner_finger",
                 "left_inner_finger_pad", "left_inner_knuckle", "right_outer_knuckle", "right_outer_finger",
                 "right_inner_finger", "right_inner_finger_pad", "right_inner_knuckle"]
PAD_L, PAD_R = "left_inner_finger_pad", "right_inner_finger_pad"
PAD_T = 0.0075
FINGER_MAX = 0.7                 # URDF finger_joint 上限
BISECT_TOL = 1e-4                # 淨寬容差 m
SLICE_N = 5


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Server:
    def __init__(self):
        self.p = subprocess.Popen(["/usr/bin/python3.12", str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"faithful server 未就緒：{line!r}")
        self.n_checks = 0

    def rpc(self, **d):
        self.p.stdin.write(json.dumps(d) + "\n"); self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def scene(self, objects, remove):
        r = self.rpc(cmd="scene", objects=objects, remove=remove)
        if not r["ok"]:
            raise RuntimeError("ApplyPlanningScene 失敗")
        return r["world"]

    def acm(self, extra=()):
        if not self.rpc(cmd="acm", extra=[list(p) for p in extra])["ok"]:
            raise RuntimeError("ACM 設定失敗")

    def check(self, states):
        self.n_checks += len(states)
        return self.rpc(cmd="check", states=states)["results"]

    def fk(self, q, finger, links):
        r = self.rpc(cmd="fk", q=list(map(float, q)), finger=float(finger), links=list(links))
        if not r["ok"]:
            raise RuntimeError("FK 失敗")
        return r["poses"]

    def close(self):
        self.p.stdin.close(); self.p.wait(timeout=10)


def obj_msg(oid, mesh_world, base):
    return dict(id=oid, vertices=(mesh_world.vertices - base).tolist(), faces=mesh_world.faces.tolist())


def pad_gap(S, q, finger):
    p = S.fk(q, finger, [PAD_L, PAD_R])
    L, R = np.array(p[PAD_L]), np.array(p[PAD_R])
    zl = quat_to_mat(L[3:])[:, 2]
    return float(abs((R[:3] - L[:3]) @ zl) - PAD_T)


def pad_z_range(g, u, k, open_half, pad_box):
    """開爪兩片指墊方塊 8 角點的 z 範圍（幾何同 grasp_gen.pad_min_z：長邊沿 u、厚沿 k、寬沿 u×k）。"""
    w = np.cross(u, k); w = w / np.linalg.norm(w)
    zs = [(g + s * open_half * k + su * pad_box[1] * u + sw * pad_box[0] * w + sk * pad_box[2] * k)[2]
          for s in (1, -1) for su in (-0.5, 0.5) for sw in (-0.5, 0.5) for sk in (-0.5, 0.5)]
    return float(min(zs)), float(max(zs))


def grasp_width(mesh_x, a, z_lo, z_hi):
    """開爪指墊 z 範圍 [z_lo, z_hi] 內 SLICE_N 個水平截面，截面頂點沿 a 的最大跨距；沒有截面則 raise。"""
    ws = []
    for z in np.linspace(z_lo, z_hi, SLICE_N):
        sec = mesh_x.section(plane_origin=[0, 0, float(z)], plane_normal=[0, 0, 1.0])
        if sec is not None and len(sec.vertices):
            ws.append(float(np.ptp(np.asarray(sec.vertices) @ np.asarray(a))))
    if not ws:
        raise RuntimeError(f"指墊 z 範圍 [{z_lo:.4f},{z_hi:.4f}] 內物體無截面")
    return max(ws), ws


def close_angle(S, q, width):
    """二分搜尋 finger_joint ∈ [0, FINGER_MAX] 使 pad_gap = width；width 超出可達範圍則 raise。"""
    g0, g1 = pad_gap(S, q, 0.0), pad_gap(S, q, FINGER_MAX)
    if not (g1 <= width <= g0):
        raise RuntimeError(f"物體寬 {width:.4f} 不在夾爪淨寬範圍 [{g1:.4f},{g0:.4f}]")
    lo, hi = 0.0, FINGER_MAX
    while True:
        mid = (lo + hi) / 2; g = pad_gap(S, q, mid)
        if abs(g - width) <= BISECT_TOL:
            return mid, g
        if g > width:
            lo = mid
        else:
            hi = mid


def attached(S, oid, mesh_world, base, q, finger):
    """目標物網格轉到 tool0 座標的附著物體（用 MoveIt FK 的 tool0 位姿）。"""
    t = np.array(S.fk(q, finger, ["tool0"])["tool0"])
    R = quat_to_mat(t[3:])
    v = (mesh_world.vertices - base - t[:3]) @ R
    return dict(id=oid, link="tool0", vertices=v.tolist(), faces=mesh_world.faces.tolist(), touch_links=GRIPPER_LINKS)


def scene_meshes(scene):
    """物體網格（同 grasp_gen.main：GT 網格 − ycb_center，依 annotations actual 的旋轉/位置擺放）；回傳 ({i: mesh}, names)。"""
    import grasp_gen as GG
    S1 = GG.S1
    sg, _ = GG.PCP.load_sg(S1.SG_ROOT / scene / "scene_graph.json")
    names = [n["name"] for n in sg["nodes"]]
    ann = json.loads((S1.label_dir(scene) / "actual" / "annotations.json").read_text())
    objs = {o["name"]: o for o in ann["images"][0]["objects"]}
    out = {}
    for i, nm in enumerate(names):
        m = GG.EM.load_mesh(nm); o = objs[nm]
        ra = o.get("rotation_axis_angle", [0, 1, 0, 0])
        R = GG.EM.aa_to_mat(ra[:3], ra[3])
        out[i] = trimesh.Trimesh((m.vertices - GG.EM.ycb_center(nm)) @ R.T + np.asarray(o["position_m"], float), m.faces,
                                 process=False)
    return out, names
