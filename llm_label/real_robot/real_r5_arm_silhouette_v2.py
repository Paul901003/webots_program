#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""real_r5_arm_silhouette_v2.py — R5-3 實機剪影 v2：手臂照 v1（tools/generate_labels.py），**夾爪改用 MoveIt URDF 幾何**。★ 新檔（2026-12-14）。v1 不動。
為什麼（SPEC_R5 §11、§11b）：generate_labels 的夾爪在全關（0.7）時內指交叉、全長 16.2 cm，與實量（24 cm、指墊合起來 1.5 cm）不符；
  MoveIt URDF（robotiq_description，mimic 關節）全關指墊尖端 23.57 cm、指墊各 0.75 cm → 與實量相符 → 夾爪用 URDF。
夾爪幾何：xacro 展開 --urdf（預設 llm_label/moveit/ur5e_2f140_realcam_f1214b_nodup.urdf.xacro），取 tool0 下游所有 link 的 visual（STL 網格／box），
  finger_joint＝--finger（rad，0＝全開、0.7＝全關），mimic 關節照 multiplier。
tool0 在 GL world：A·fk_DH(q)；檢查：URDF base_link→tool0 與 fk_DH 只差一個固定轉換（隨機 200 組，殘差 > 0.1 mm raise）。
相機、內參、去畸變、座標對齊（A、B 閉式解）全同 v1。
輸出 --out（已存在 raise）：view_*_arm.png（255＝手臂/夾爪）、view_*_undist.png、view_*_overlay.png、build_meta.json。
用法：./real_r5_arm_silhouette_v2.py --session runs/r5/r5g --out runs/r5/r5g_arm --finger 0.0
"""
import argparse, contextlib, datetime, glob, hashlib, io, json, math, socket, subprocess, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import real_r5_arm_silhouette as V1  # noqa: E402  （載入 generate_labels、pyrender、cv2）
GL, cv2, pyrender = V1.GL, V1.cv2, V1.pyrender
import trimesh  # noqa: E402

PKG_SHARE = {"robotiq_description": REPO / "ros2_ws/install/robotiq_description/share/robotiq_description",
             "ur_description": Path("/opt/ros/jazzy/share/ur_description")}
GRIP_LINK_PREFIX = ("robotiq", "left_", "right_")


def xacro_expand(path):
    cmd = f"source /opt/ros/jazzy/setup.bash && source {REPO}/ros2_ws/install/setup.bash && xacro {path}"
    return subprocess.run(["bash", "-c", cmd], check=True, capture_output=True, text=True).stdout


def rot(ax, t):
    ax = np.array(ax, float); ax = ax / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def origin_tf(o):
    M = np.eye(4)
    if o is not None:
        r = [float(v) for v in (o.get("rpy") or "0 0 0").split()]
        M[:3, :3] = rot([0, 0, 1], r[2]) @ rot([0, 1, 0], r[1]) @ rot([1, 0, 0], r[0])
        M[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
    return M


class Urdf:
    def __init__(self, text):
        self.root = ET.fromstring(text); self.J = {}
        for j in self.root.findall("joint"):
            a, m = j.find("axis"), j.find("mimic")
            self.J[j.find("child").get("link")] = dict(name=j.get("name"), parent=j.find("parent").get("link"), type=j.get("type"),
                                                       O=origin_tf(j.find("origin")),
                                                       axis=[float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()],
                                                       mimic=(m.get("joint"), float(m.get("multiplier", "1")), float(m.get("offset", "0"))) if m is not None else None)
        self.links = {l.get("name"): l for l in self.root.findall("link")}

    def angle(self, jd, qmap):
        if jd["mimic"]:
            return qmap.get(jd["mimic"][0], 0.0) * jd["mimic"][1] + jd["mimic"][2]
        return qmap.get(jd["name"], 0.0)

    def tf(self, link, stop, qmap):
        """stop 座標系下 link 的位姿。"""
        if link == stop:
            return np.eye(4)
        jd = self.J[link]; M = jd["O"].copy()
        if jd["type"] in ("revolute", "continuous"):
            Q = np.eye(4); Q[:3, :3] = rot(jd["axis"], self.angle(jd, qmap)); M = M @ Q
        return self.tf(jd["parent"], stop, qmap) @ M

    def downstream(self, root):
        out, stack = [], [root]
        while stack:
            p = stack.pop()
            for c, jd in self.J.items():
                if jd["parent"] == p:
                    out.append(c); stack.append(c)
        return out

    def visual_meshes(self, link):
        res = []
        for v in self.links[link].findall("visual"):
            O = origin_tf(v.find("origin")); g = v.find("geometry")
            if g.find("mesh") is not None:
                fn = g.find("mesh").get("filename"); assert fn.startswith("package://"), fn
                pkg, rel = fn[len("package://"):].split("/", 1); p = PKG_SHARE[pkg] / rel
                mesh = trimesh.load(str(p), force="mesh")
                sc = g.find("mesh").get("scale")
                if sc:
                    mesh.apply_scale([float(s) for s in sc.split()])
                res.append((mesh, O, str(p)))
            elif g.find("box") is not None:
                res.append((trimesh.creation.box(extents=[float(s) for s in g.find("box").get("size").split()]), O, "box"))
            else:
                raise RuntimeError(f"{link} 有不支援的 visual 幾何")
        return res


def gripper_nodes(U, T_world_tool0, finger):
    nodes, used = [], []
    for l in U.downstream("tool0"):
        if not l.startswith(GRIP_LINK_PREFIX):
            continue
        Tl = T_world_tool0 @ U.tf(l, "tool0", {"finger_joint": finger})
        for mesh, O, src in U.visual_meshes(l):
            nodes.append((mesh, Tl @ O)); used.append((l, src))
    return nodes, used


def check_tool0_vs_dh(U, n=200):
    J6 = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    rng = np.random.default_rng(1); Qs = rng.uniform(-math.pi, math.pi, (n, 6))
    D = [U.tf("tool0", "base_link", dict(zip(J6, q))) @ np.linalg.inv(V1.fk(q)) for q in Qs]   # 應為常數（base_link←DH base）
    C = D[0]; err = max(np.linalg.norm(d[:3, 3] - C[:3, 3]) * 1000 + np.abs(d[:3, :3] - C[:3, :3]).max() * 1000 for d in D)
    if err > 0.1:
        raise RuntimeError(f"URDF tool0 與 DH 法蘭不是固定轉換（殘差 {err:.3f}）")
    return C, err


def render(q, Tcam_cv, K, w, h, U, A, finger):
    with contextlib.redirect_stdout(io.StringIO()):
        arm = GL.load_robot_scene_nodes(GL.PROTO_MESH_DIR, list(q))
    grip, used = gripper_nodes(U, A @ V1.fk(q), finger)
    scene = pyrender.Scene(bg_color=[0, 0, 0, 255]); smap = {}
    for mesh, tf in arm + grip:
        smap[scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False), pose=tf)] = GL.SEG_ROBOT
    scene.add(pyrender.IntrinsicsCamera(fx=K[0][0], fy=K[1][1], cx=K[0][2], cy=K[1][2], znear=0.01, zfar=10.0), pose=Tcam_cv @ np.diag([1, -1, -1, 1]))
    r = pyrender.OffscreenRenderer(w, h)
    try:
        seg, _ = r.render(scene, flags=pyrender.RenderFlags.SEG, seg_node_map=smap)
    finally:
        r.delete()
    return (seg[:, :, 0] == 1).astype(np.uint8) * 255, used


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--session", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--finger", type=float, required=True, help="finger_joint rad：0＝全開、0.7＝全關")
    ap.add_argument("--urdf", default=str(REPO / "llm_label/moveit/ur5e_2f140_realcam_f1214b_nodup.urdf.xacro"))
    ap.add_argument("--views", nargs="*", default=None, help="只做這些視角（小子集檢查用）")
    a = ap.parse_args(); sd, od = Path(a.session), Path(a.out)
    if od.exists():
        raise FileExistsError(od)
    if not 0.0 <= a.finger <= 0.7:
        raise ValueError("finger 超出 0–0.7")
    text = xacro_expand(a.urdf); U = Urdf(text)
    C, terr = check_tool0_vs_dh(U); print(f"URDF tool0 ＝ DH 法蘭（固定轉換殘差 {terr:.4f}）", flush=True)
    rng = np.random.default_rng(0); A, B = V1.solve_align(rng.uniform(-math.pi, math.pi, (200, 6)))
    pmax, pmed, amax = V1.align_residual(A, B, rng.uniform(-math.pi, math.pi, (200, 6)))
    print(f"座標對齊：位置殘差 中位 {pmed:.2f} mm、最大 {pmax:.2f} mm；角度最大 {amax:.4f}°", flush=True)
    if pmax > V1.ALIGN_MAX_MM or amax > V1.ALIGN_MAX_DEG:
        raise RuntimeError("座標對齊殘差超過門檻")
    files = sorted(glob.glob(str(sd / "view_*.json")))
    if len(files) != 12:
        raise RuntimeError(f"{sd} 有 {len(files)} 個視角 json（應 12）")
    if a.views:
        files = [f for f in files if Path(f).stem in a.views]
        if len(files) != len(a.views):
            raise RuntimeError(f"--views 有找不到的：{a.views}")
    od.mkdir(parents=True); per = []; used = None
    for f in files:
        J = json.loads(Path(f).read_text()); bm = J["build_meta"]; nm = J["view"]
        K, dist = np.array(bm["K"], float), np.array(bm["dist"], float)
        X = np.eye(4); X[:3, :3] = V1.rpy(bm["X_rpy"]); X[:3, 3] = bm["X_t"]
        img = cv2.imread(str(sd / J["image"])); h, w = img.shape[:2]; und = cv2.undistort(img, K, dist)
        q = np.array(J["q_rad"]); m, used = render(q, A @ V1.fk(q) @ X, K, w, h, U, A, a.finger)
        ov = und.copy(); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov, cs, -1, (0, 0, 255), 2)
        cv2.imwrite(str(od / f"{nm}_arm.png"), m); cv2.imwrite(str(od / f"{nm}_undist.png"), und); cv2.imwrite(str(od / f"{nm}_overlay.png"), ov)
        ys, xs = np.nonzero(m)
        per.append(dict(view=nm, arm_px=int(len(xs)), arm_frac=round(float((m > 0).mean()), 4),
                        bbox_uv=[int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())] if len(xs) else None,
                        json=str(f), json_sha=hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16]))
        print(f"   {nm}：剪影 {per[-1]['arm_frac'] * 100:.1f}% 畫面、範圍 u,v {per[-1]['bbox_uv']}", flush=True)
    meta = dict(script="llm_label/real_robot/real_r5_arm_silhouette_v2.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R5_empty_table.md §11b",
                built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(), session=str(sd), finger_joint=a.finger,
                urdf=a.urdf, urdf_expanded_sha=hashlib.sha256(text.encode()).hexdigest()[:16], tool0_vs_dh_err=terr,
                gripper_parts=sorted(set(f"{l}:{Path(s).name}" for l, s in used)),
                align=dict(A=A.round(6).tolist(), B=B.round(6).tolist(), pos_max_mm=round(pmax, 3), pos_med_mm=round(pmed, 3), ang_max_deg=round(amax, 5), n_fit=200, n_test=200),
                arm_mesh=GL.PROTO_MESH_DIR, undistort="cv2.undistort(img, K, dist)，新 K＝原 K", views=per, argv=sys.argv)
    (od / "build_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False)); print(f"→ {od}")


if __name__ == "__main__":
    main()
