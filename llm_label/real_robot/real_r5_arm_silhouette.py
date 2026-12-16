#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""real_r5_arm_silhouette.py — R5-3：實機 12 視角的手臂＋夾爪剪影（SPEC_R5 §11；使用者確認規格、夾爪「目前都是關上的」）。★ 新檔。
- 手臂/夾爪 mesh 與 FK：tools/generate_labels.py（同模擬剪影 srp/stage1_hull/arm_silhouette.py）；夾爪 finger_angle＝CLOSED（Webots proto maxPosition 0.7＝全關）。
- 座標對齊（閉式解，先驗證）：GL_toolSlot(q) ＝ A·fk_DH(q)·B；隨機 200 組關節解 A、B（旋轉＝Kronecker 線性零空間＋SVD 正交化，平移＝線性最小平方），
  另 200 組驗證：位置殘差 > ALIGN_MAX_MM 或角度 > ALIGN_MAX_DEG → raise。
- 相機：T_GLworld_cam ＝ A·fk(q)·X（X＝plan/拍照 metadata 的 f1214b X；OpenCV 軸向 +z 前），pyrender 相機＝其右乘 diag(1,−1,−1)。內參＝每張 json 的 K（針孔，不含畸變）。
- 實拍：cv2.undistort(img, K, dist)（新 K＝原 K）→ 與剪影同為針孔幾何。
輸出 --out（已存在 raise）：view_*_arm.png（255＝手臂/夾爪）、view_*_undist.png、view_*_overlay.png（剪影輪廓紅線疊去畸變實拍）、build_meta.json。
用法：./real_r5_arm_silhouette.py --session runs/r5/r5f --out runs/r5/r5f_arm
"""
import argparse, contextlib, datetime, glob, hashlib, io, json, math, socket, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import generate_labels as GL  # noqa: E402  （會設 PYOPENGL_PLATFORM=egl）
import cv2  # noqa: E402
import pyrender  # noqa: E402

CLOSED = 0.7
ALIGN_MAX_MM, ALIGN_MAX_DEG = 1.0, 0.05
DH_D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]; DH_A = [0, -0.425, -0.3922, 0, 0, 0]; DH_AL = [math.pi / 2, 0, 0, math.pi / 2, -math.pi / 2, 0]


def fk(q):
    T = np.eye(4)
    for i in range(6):
        ct, st, ca, sa = math.cos(q[i]), math.sin(q[i]), math.cos(DH_AL[i]), math.sin(DH_AL[i])
        T = T @ np.array([[ct, -st * ca, st * sa, DH_A[i] * ct], [st, ct * ca, -ct * sa, DH_A[i] * st], [0, sa, ca, DH_D[i]], [0, 0, 0, 1]])
    return T


def gl_tool(q):
    return GL._ur5e_link_transforms(list(q))["wrist_3"] @ GL._tf([0, 0.1, 0])


def solve_align(Qs):
    """GL(q)·Xm ＝ Y·fk(q)（Xm＝B⁻¹、Y＝A）。"""
    M = [np.hstack([np.kron(np.eye(3), gl_tool(q)[:3, :3]), -np.kron(fk(q)[:3, :3].T, np.eye(3))]) for q in Qs]
    v = np.linalg.svd(np.vstack(M))[2][-1]
    if np.linalg.det(v[:9].reshape(3, 3, order="F")) < 0:
        v = -v

    def proj(m):
        u, _, vt = np.linalg.svd(m.reshape(3, 3, order="F")); return u @ vt
    RX, RY = proj(v[:9]), proj(v[9:])
    Aa, bb = [], []
    for q in Qs:
        G, F = gl_tool(q), fk(q); Aa.append(np.hstack([G[:3, :3], -np.eye(3)])); bb.append(RY @ F[:3, 3] - G[:3, 3])
    t = np.linalg.lstsq(np.vstack(Aa), np.hstack(bb), rcond=None)[0]
    Xm = np.eye(4); Xm[:3, :3] = RX; Xm[:3, 3] = t[:3]; Y = np.eye(4); Y[:3, :3] = RY; Y[:3, 3] = t[3:]
    return Y, np.linalg.inv(Xm)


def align_residual(A, B, Qs):
    pe, ae = [], []
    for q in Qs:
        E = np.linalg.inv(gl_tool(q)) @ A @ fk(q) @ B; pe.append(np.linalg.norm(E[:3, 3]) * 1000)
        ae.append(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(E[:3, :3]) - 1) / 2)))))
    return float(np.max(pe)), float(np.median(pe)), float(np.max(ae))


def render(q, Tcam_cv, K, w, h):
    with contextlib.redirect_stdout(io.StringIO()):
        nodes = GL.load_robot_scene_nodes(GL.PROTO_MESH_DIR, list(q)) + GL.load_gripper_nodes(GL.GRIPPER_MESH_DIR, list(q), CLOSED)
    scene = pyrender.Scene(bg_color=[0, 0, 0, 255]); smap = {}
    for mesh, tf in nodes:
        smap[scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False), pose=tf)] = GL.SEG_ROBOT
    scene.add(pyrender.IntrinsicsCamera(fx=K[0][0], fy=K[1][1], cx=K[0][2], cy=K[1][2], znear=0.01, zfar=10.0), pose=Tcam_cv @ np.diag([1, -1, -1, 1]))
    r = pyrender.OffscreenRenderer(w, h)
    try:
        seg, _ = r.render(scene, flags=pyrender.RenderFlags.SEG, seg_node_map=smap)
    finally:
        r.delete()
    return (seg[:, :, 0] == 1).astype(np.uint8) * 255


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--session", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    sd, od = Path(a.session), Path(a.out)
    if od.exists():
        raise FileExistsError(od)
    rng = np.random.default_rng(0); A, B = solve_align(rng.uniform(-math.pi, math.pi, (200, 6)))
    pmax, pmed, amax = align_residual(A, B, rng.uniform(-math.pi, math.pi, (200, 6)))
    print(f"座標對齊：位置殘差 中位 {pmed:.2f} mm、最大 {pmax:.2f} mm；角度最大 {amax:.4f}°", flush=True)
    if pmax > ALIGN_MAX_MM or amax > ALIGN_MAX_DEG:
        raise RuntimeError("座標對齊殘差超過門檻")
    files = sorted(glob.glob(str(sd / "view_*.json")))
    if len(files) != 12:
        raise RuntimeError(f"{sd} 有 {len(files)} 個視角 json（應 12）")
    od.mkdir(parents=True); per = []
    for f in files:
        J = json.loads(Path(f).read_text()); bm = J["build_meta"]; nm = J["view"]
        K, dist = np.array(bm["K"], float), np.array(bm["dist"], float)
        X = np.eye(4); X[:3, :3] = rpy(bm["X_rpy"]); X[:3, 3] = bm["X_t"]   # 同 capture 的 rpy_mat（Rz·Ry·Rx）
        img = cv2.imread(str(sd / J["image"])); h, w = img.shape[:2]
        und = cv2.undistort(img, K, dist)
        q = np.array(J["q_rad"]); Tc = A @ fk(q) @ X
        m = render(q, Tc, K, w, h)
        ov = und.copy(); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov, cs, -1, (0, 0, 255), 2)
        cv2.imwrite(str(od / f"{nm}_arm.png"), m); cv2.imwrite(str(od / f"{nm}_undist.png"), und); cv2.imwrite(str(od / f"{nm}_overlay.png"), ov)
        per.append(dict(view=nm, arm_px=int((m > 0).sum()), arm_frac=round(float((m > 0).mean()), 4), json=str(f), json_sha=hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16]))
        print(f"   {nm}：剪影 {per[-1]['arm_frac'] * 100:.1f}% 畫面", flush=True)
    meta = dict(script="llm_label/real_robot/real_r5_arm_silhouette.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R5_empty_table.md §11",
                built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(), session=str(sd), finger_angle=CLOSED,
                align=dict(A=A.round(6).tolist(), B=B.round(6).tolist(), pos_max_mm=round(pmax, 3), pos_med_mm=round(pmed, 3), ang_max_deg=round(amax, 5), n_fit=200, n_test=200),
                mesh=dict(arm=GL.PROTO_MESH_DIR, gripper=GL.GRIPPER_MESH_DIR), undistort="cv2.undistort(img, K, dist)，新 K＝原 K", views=per, argv=sys.argv)
    (od / "build_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False)); print(f"→ {od}")


def rpy(r):
    cr, sr, cp, sp, cy, sy = math.cos(r[0]), math.sin(r[0]), math.cos(r[1]), math.sin(r[1]), math.cos(r[2]), math.sin(r[2])
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


if __name__ == "__main__":
    main()
