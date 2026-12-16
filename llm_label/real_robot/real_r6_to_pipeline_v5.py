#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""real_r6_to_pipeline_v5.py — ★ 新檔（2026-12-16，SPEC_R8b_overlap_timeline.md §2.1）：＝v4 的逐張處理，改成「邊拍邊轉」。v4 不動。
與 v4 的差別（每張的計算逐行相同：去畸變 K_new、Twb2 位姿、名稱檢查用 Twb、夾爪遮罩單應、手臂 FK 剪影）：
  - 開始（拍照前）就由拍照規劃檔（--plan 的 metadata K／dist／views）＋板子中心＋calib 算出 K_new、Twb、Twb2、對齊 A/B，
    寫 <run>/real_K.json（內容同 v4）與 <run>/r6_input_pre.json（base_world、Twb2、K_new、預期 12 個視角名）→ session 在 t0 就能用。
    v4 的 K_new 由第 1 張的 K 算、W×H＝影像大小；v5 用規劃檔 K／dist 與拍照固定 1280×720（real_r5_capture_v6.py:53），每張再斷言 json 的 K／dist／影像大小與之相同。
    對齊 A/B：v4 在第 1 張時用 default_rng(0) 求，與視角無關 → v5 開始時同樣 default_rng(0) 求，結果相同。
  - 監看 --session 目錄（拍照程式建立；先寫 png、後寫 json → 以 json 出現為「這張拍完」），出現就處理那張；
    每張處理完寫 <run>/stream/<view>.done（最後寫，session 看到它才複製）。
  - 12 張到齊 → 寫 r6_input_meta.json（欄位同 v4，views 依視角名排序＝v4 的 sorted(glob) 順序；script 改 v5）。
  - 失敗即停：視角名不在規劃檔、K 不符、某張連續 --idle-timeout 秒（預設 180）沒有新照片 → raise（run_r8b 會一起關）。
用法：real_r6_to_pipeline_v5.py --session runs/r5/<名> --plan runs/r5/planned_paths_real_f1214b.json --gripper-mask runs/r5/gripper_mask_open.png --run <inp run> --scene nb3_scene9002
"""
import argparse, datetime, json, math, socket, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_r6_to_pipeline_v4 as V4  # noqa: E402
V1, AF, RV, cv2 = V4.V1, V4.AF, V4.RV, V4.cv2
W_CAP, H_CAP = 1280, 720   # real_r5_capture_v6.py:53


def main():
    ap = argparse.ArgumentParser()
    for k in ("--session", "--plan", "--gripper-mask", "--run", "--scene"):
        ap.add_argument(k, required=True)
    ap.add_argument("--board-center", default=str(HERE / "runs/r5/board_center_f1214b.json"))
    ap.add_argument("--calib", default=str(HERE / "runs/calib/current_3090_f1214b.json"))
    ap.add_argument("--idle-timeout", type=float, default=180.0)
    a = ap.parse_args()
    sd, run, sc = Path(a.session), Path(a.run).resolve(), a.scene
    if run.exists():
        raise FileExistsError(run)
    g = sc.split("_")[0]
    cap = run / "data/captures_fast" / f"multi_{g}" / sc; armd = run / "data/eval/srp_arm_masks" / sc; vald = run / "data/eval/real_valid" / sc; st = run / "stream"
    BC = json.loads(Path(a.board_center).read_text()); CUR = json.loads(Path(a.calib).read_text())
    psi, d, tz = math.radians(BC["psi_deg"]), BC["d_m"], CUR["table"]["table_z_m"]
    c, s = math.cos(-psi), math.sin(-psi); Twb = np.eye(4); Twb[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; Twb[:3, 3] = [0.35 - d, 0, -tz]
    cb = np.array(BC["center_base_m"][:2], float)
    Twb2 = np.eye(4); Twb2[:3, :3] = np.diag([-1.0, -1.0, 1.0]); Twb2[:3, 3] = [0.35 + cb[0], cb[1], -tz]
    for T_ in (Twb, Twb2):
        pc = T_ @ np.array([cb[0], cb[1], 0.0, 1.0])
        if abs(pc[0] - 0.35) > 2e-3 or abs(pc[1]) > 2e-3:
            raise RuntimeError(f"板子中心沒送到 (0.35,0)：{pc[:2]}（d／ψ 與 center_base_m 不一致）")
    Rrel = Twb2 @ np.linalg.inv(Twb)
    if abs(Rrel[2, 2] - 1) > 1e-9 or abs(Rrel[0, 2]) + abs(Rrel[1, 2]) > 1e-9:
        raise RuntimeError("Twb2·Twb⁻¹ 不是純 z 旋轉")
    P = json.loads(Path(a.plan).read_text()); PM = P["metadata"]
    names = sorted(v["name"] for v in P["views"] if v["name"].startswith("view_"))
    if len(names) != 12:
        raise RuntimeError(f"規劃檔視角 {len(names)} 個：{names}")
    Kr0, D0 = np.array(PM["K"], float), np.array(PM["dist"], float); W, H = W_CAP, H_CAP
    Ks = cv2.getOptimalNewCameraMatrix(Kr0, D0, (W, H), 0, (W, H))[0]
    m1, m2 = cv2.initUndistortRectifyMap(Kr0, D0, None, Ks, (W, H), cv2.CV_32FC1)
    Hm = Kr0 @ np.linalg.inv(Ks)
    G = cv2.imread(a.gripper_mask, 0)
    if G is None:
        raise FileNotFoundError(a.gripper_mask)
    Gs = cv2.warpPerspective(G, Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0) > 127
    rng = np.random.default_rng(0)
    A, B = V1.solve_align(rng.uniform(-math.pi, math.pi, (200, 6)))
    pmax, pmed, amax = V1.align_residual(A, B, rng.uniform(-math.pi, math.pi, (200, 6)))
    if pmax > V1.ALIGN_MAX_MM or amax > V1.ALIGN_MAX_DEG:
        raise RuntimeError("座標對齊殘差超過門檻")
    for p in (cap, armd, vald, st):
        p.mkdir(parents=True)
    (run / "real_K.json").write_text(json.dumps(dict(K=Ks.tolist(), width=W, height=H, source="real_r6_to_pipeline_v4.py：getOptimalNewCameraMatrix alpha=0", K_real=Kr0.tolist(), dist=D0.tolist()), indent=1))
    (run / "r6_input_pre.json").write_text(json.dumps(dict(script="llm_label/real_robot/real_r6_to_pipeline_v5.py", scene=sc, session=str(sd), plan=a.plan,
                                                            base_world=Twb2[:3, 3].tolist(), Twb2=Twb2.tolist(), K_new=Ks.tolist(), views=names,
                                                            built=datetime.datetime.now().isoformat(timespec="seconds")), indent=1))
    print(f"[v5] 開始前就緒：底座 world {Twb2[:3, 3].round(4).tolist()}；等 {sd} 的 12 張", flush=True)
    per, last = {}, time.time()
    while len(per) < 12:
        new = sorted(set(p.stem for p in sd.glob("view_*.json")) - set(per)) if sd.is_dir() else []
        if not new:
            if time.time() - last > a.idle_timeout:
                raise TimeoutError(f"{a.idle_timeout:.0f} s 沒有新照片（已 {len(per)}／12）")
            time.sleep(0.2); continue
        for nm0 in new:
            f = sd / f"{nm0}.json"; J = json.loads(f.read_text()); bm = J["build_meta"]; nm = J["view"]
            if nm != nm0 or nm not in names:
                raise RuntimeError(f"視角名 {nm}（檔 {nm0}）不在規劃檔 {names}")
            if np.abs(np.array(bm["K"], float) - Kr0).max() > 1e-9 or np.abs(np.array(bm["dist"], float) - D0).max() > 1e-12:
                raise RuntimeError(f"{nm}：拍照 K／dist 與規劃檔不同")
            if abs(bm["X_t"][0] - CUR["X_flange_cam"][0][3]) > 1e-6:
                raise RuntimeError(f"{nm}：拍照 X 與 --calib 不一致")
            img = cv2.imread(str(sd / J["image"]))
            if img is None or img.shape[:2] != (H, W):
                raise RuntimeError(f"{nm}：影像讀不到或大小不是 {W}×{H}")
            out = cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid = cv2.remap(np.full((H, W), 255, np.uint8), m1, m2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if (valid == 0).any():
                raise RuntimeError(f"{nm}：alpha=0 仍有 {(valid == 0).sum()} 個無影像像素")
            X = np.eye(4); X[:3, :3] = V1.rpy(bm["X_rpy"]); X[:3, 3] = bm["X_t"]; q = np.array(J["q_rad"])
            arm = AF.render_arm_only(q, A @ V1.fk(q) @ X, Ks.tolist(), W, H)
            name2 = RV.el_az_name((Twb @ V1.fk(q) @ X)[:3, 3], RV.TARGET)
            Twc = Twb2 @ V1.fk(q) @ X
            if name2 != nm:
                raise RuntimeError(f"位姿重算名稱 {name2} ≠ 拍照名稱 {nm}")
            Rb = Twc[:3, :3] @ V4.BODY_TO_OPENCV; r, p, y = V4.rpy_of(Rb)
            pos = dict(zip("xyz", Twc[:3, 3].tolist()))
            pose = dict(capture_name=nm, camera=dict(position_m=pos, rotation_rpy_rad=dict(roll=r, pitch=p, yaw=y),
                                                     rotation_rpy_deg=dict(roll=math.degrees(r), pitch=math.degrees(p), yaw=math.degrees(y))),
                        joint_deg=[math.degrees(v) for v in q], files=dict(rgb=f"{nm}.png", depth_visualization=None, depth_raw_npy=None),
                        source=dict(real_json=str(f.resolve()), real_json_sha=V4.sha(f), script="llm_label/real_robot/real_r6_to_pipeline_v5.py"))
            cv2.imwrite(str(cap / f"{nm}.png"), out); cv2.imwrite(str(vald / f"{nm}_valid.png"), valid)
            (cap / f"{nm}_pose.json").write_text(json.dumps(pose, indent=2))
            am = ((arm | Gs).astype(np.uint8)) * 255; cv2.imwrite(str(armd / f"{nm}_arm.png"), am)
            per[nm] = dict(view=nm, cam_world=[round(v, 4) for v in Twc[:3, 3]], valid_frac=round(float((valid > 0).mean()), 4),
                           arm_fk_px=int(arm.sum()), gripper_px=int(Gs.sum()), image_sha=V4.sha(sd / J["image"]))
            (st / f"{nm}.done").write_text(datetime.datetime.now().isoformat(timespec="milliseconds"))
            last = time.time()
            print(f"[v5] {len(per):2d}/12 {nm}：相機 world {per[nm]['cam_world']}、夾爪 {per[nm]['gripper_px']} px、手臂 FK {per[nm]['arm_fk_px']} px", flush=True)
    (run / "r6_input_meta.json").write_text(json.dumps(dict(
        script="llm_label/real_robot/real_r6_to_pipeline_v5.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R8b_overlap_timeline.md §2.1",
        built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(), session=str(sd), scene=sc,
        K_real=Kr0.tolist(), K_new=Ks.tolist(), real_K_json=str(run / "real_K.json"), Twb=Twb.tolist(), Twb2=Twb2.tolist(), base_world=Twb2[:3, 3].tolist(),
        board_center=a.board_center, board_center_sha=V4.sha(a.board_center), calib=a.calib, calib_sha=V4.sha(a.calib), plan=a.plan, plan_sha=V4.sha(a.plan),
        gripper_mask=a.gripper_mask, gripper_mask_sha=V4.sha(a.gripper_mask), views=[per[k] for k in sorted(per)], argv=sys.argv), indent=1, ensure_ascii=False))
    (st / "ALL.done").write_text("12")
    print(f"[v5] → {run}", flush=True)


if __name__ == "__main__":
    main()
