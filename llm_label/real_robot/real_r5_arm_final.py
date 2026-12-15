#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""real_r5_arm_final.py — R5-3 最終實機剪影＝夾爪固定遮罩（實拍 SAM）∪ 手臂 FK 剪影（不含夾爪）。★ 新檔（2026-12-14）。
依據（SPEC_R5 §11b，使用者確認）：
- 夾爪與相機剛性相連、拍攝時固定全開（capture v7/v8 ensure_open）→ 每張影像夾爪像素相同 → 用一張固定遮罩。
- 夾爪遮罩＝管線同一支 MobileSAMv2（/home/cho/webots_program/mobilesamv2/mobilesamv2_seg.py）在 r5g el90 去畸變影像上的 mask_005（左指）＋mask_009（右指），
  使用者看 12 張疊圖後確認（「這個比剛剛的準很多」）。URDF 渲染的夾爪比實物小（§11b），不用。
- 手臂（底座～wrist_3，不含夾爪）：generate_labels.load_robot_scene_nodes＋real_r5_arm_silhouette 的閉式座標對齊、實機 K、X。
- 全部在去畸變影像幾何（使用者選 (a)：cv2.undistort，新 K＝原 K）。
輸出：--gripper-out（夾爪遮罩 png＋同名 .json provenance）；--out/view_*_arm.png（255＝手臂或夾爪）、view_*_overlay.png、build_meta.json。皆已存在 raise。
用法：./real_r5_arm_final.py --session runs/r5/r5g --undist-dir runs/r5/r5g_arm --sam-view runs/r5/r5g_sam/view_el90 --sam-masks mask_005 mask_009 \
        --gripper-out runs/r5/gripper_mask_open.png --out runs/r5/r5g_arm_final
"""
import argparse, contextlib, datetime, glob, hashlib, io, json, math, socket, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_r5_arm_silhouette as V1  # noqa: E402
GL, cv2, pyrender = V1.GL, V1.cv2, V1.pyrender

SAM_SCRIPT = Path("/home/cho/webots_program/mobilesamv2/mobilesamv2_seg.py")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def render_arm_only(q, Tcam_cv, K, w, h):
    with contextlib.redirect_stdout(io.StringIO()):
        nodes = GL.load_robot_scene_nodes(GL.PROTO_MESH_DIR, list(q))
    scene = pyrender.Scene(bg_color=[0, 0, 0, 255]); smap = {}
    for mesh, tf in nodes:
        smap[scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False), pose=tf)] = GL.SEG_ROBOT
    scene.add(pyrender.IntrinsicsCamera(fx=K[0][0], fy=K[1][1], cx=K[0][2], cy=K[1][2], znear=0.01, zfar=10.0), pose=Tcam_cv @ np.diag([1, -1, -1, 1]))
    r = pyrender.OffscreenRenderer(w, h)
    try:
        seg, _ = r.render(scene, flags=pyrender.RenderFlags.SEG, seg_node_map=smap)
    finally:
        r.delete()
    return seg[:, :, 0] == 1


def main():
    ap = argparse.ArgumentParser()
    for k in ("--session", "--undist-dir", "--sam-view", "--gripper-out", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--sam-masks", nargs="+", required=True)
    a = ap.parse_args()
    sd, ud, sv, gp, od = Path(a.session), Path(a.undist_dir), Path(a.sam_view), Path(a.gripper_out), Path(a.out)
    for p in (gp, gp.with_suffix(".json"), od):
        if p.exists():
            raise FileExistsError(p)
    # ---- 夾爪遮罩 ----
    G = None; parts = []
    for nm in a.sam_masks:
        mp = sv / "masks" / f"{nm}.png"; m = cv2.imread(str(mp), 0)
        if m is None:
            raise FileNotFoundError(mp)
        b = m > 127; G = b if G is None else (G | b); parts.append(dict(mask=str(mp), sha=sha(mp), px=int(b.sum())))
    src_img = ud / f"{sv.name}_undist.png"
    gp.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(gp), G.astype(np.uint8) * 255)
    gp.with_suffix(".json").write_text(json.dumps(dict(
        what="Robotiq 2F-140 全開（URCap POS 0）在實機相機影像中的固定遮罩（去畸變幾何）",
        script="llm_label/real_robot/real_r5_arm_final.py", built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
        sam_script=str(SAM_SCRIPT), sam_script_sha=sha(SAM_SCRIPT), sam_view=str(sv), source_image=str(src_img), source_image_sha=sha(src_img),
        parts=parts, px=int(G.sum()), shape=list(G.shape), chosen_by="使用者看 12 張疊圖確認（2026-12-14）",
        valid_if="夾爪全開、相機支架未動、標定 f1214b（intr_f1210h_f1214b）；任一改變須重做",
        spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R5_empty_table.md §11b"), indent=1, ensure_ascii=False))
    print(f"夾爪遮罩 {int(G.sum())} px → {gp}", flush=True)
    # ---- 每視角 ----
    rng = np.random.default_rng(0); A, B = V1.solve_align(rng.uniform(-math.pi, math.pi, (200, 6)))
    pmax, pmed, amax = V1.align_residual(A, B, rng.uniform(-math.pi, math.pi, (200, 6)))
    if pmax > V1.ALIGN_MAX_MM or amax > V1.ALIGN_MAX_DEG:
        raise RuntimeError("座標對齊殘差超過門檻")
    files = sorted(glob.glob(str(sd / "view_*.json")))
    if len(files) != 12:
        raise RuntimeError(f"{sd} 有 {len(files)} 個視角 json（應 12）")
    od.mkdir(parents=True); per = []
    for f in files:
        J = json.loads(Path(f).read_text()); bm = J["build_meta"]; nm = J["view"]
        und = cv2.imread(str(ud / f"{nm}_undist.png"))
        if und is None or und.shape[:2] != G.shape:
            raise RuntimeError(f"{nm} 去畸變影像缺或尺寸不符")
        X = np.eye(4); X[:3, :3] = V1.rpy(bm["X_rpy"]); X[:3, 3] = bm["X_t"]; q = np.array(J["q_rad"])
        arm = render_arm_only(q, A @ V1.fk(q) @ X, bm["K"], und.shape[1], und.shape[0])
        m = (arm | G).astype(np.uint8) * 255
        ov = und.copy(); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov, cs, -1, (0, 255, 0), 1)
        cv2.imwrite(str(od / f"{nm}_arm.png"), m); cv2.imwrite(str(od / f"{nm}_overlay.png"), ov)
        per.append(dict(view=nm, arm_fk_px=int(arm.sum()), gripper_px=int(G.sum()), union_px=int((m > 0).sum()), json=str(f), json_sha=sha(f)))
        print(f"   {nm}：手臂 FK {per[-1]['arm_fk_px']} px、夾爪 {per[-1]['gripper_px']} px、合計 {per[-1]['union_px']} px", flush=True)
    (od / "build_meta.json").write_text(json.dumps(dict(
        script="llm_label/real_robot/real_r5_arm_final.py", built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
        session=str(sd), undist_dir=str(ud), gripper_mask=str(gp), gripper_mask_sha=sha(gp),
        align=dict(A=A.round(6).tolist(), B=B.round(6).tolist(), pos_max_mm=round(pmax, 3), pos_med_mm=round(pmed, 3), ang_max_deg=round(amax, 5)),
        arm_mesh=GL.PROTO_MESH_DIR, geometry="去畸變（cv2.undistort，新 K＝原 K）", views=per, argv=sys.argv), indent=1, ensure_ascii=False))
    print(f"→ {od}")


if __name__ == "__main__":
    main()
