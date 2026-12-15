#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""real_r6_to_pipeline_v4.py — ★ 新檔（2026-12-14，SPEC_R6b_session_real.md §1、§2 段 0）：＝ v3，唯一差別：寫出的相機位姿改用 Twb2（世界座標軸與模擬底座同方向）：
  Twb2＝平移(0.35−cbx′, −cby′, −TABLE_Z)·Rz(180°)，(cbx′, cby′)＝Rz(180°)·board_center 的 center_base_m xy → 板子中心仍在 (0.35, 0)、桌面 z 0；
  實機底座在新世界＝Twb2 平移（約 (−0.1476, 0.4902, −0.0028)），規劃端 BASE 換成它（w_oracle_pp_real）。
  視角名稱檢查仍用 v3 的 Twb（A-3 名稱是在板子方位角下定的）；另斷言 Twb2·Twb⁻¹ 是繞板子中心的純 z 旋轉、Twb 與 Twb2 都把板子中心送到 (0.35, 0)。
  輸出寫 r6_input_meta.json 的 Twb2、base_world（完整精度）。v3 不動。
原說明：real_r6_to_pipeline_v3.py — ★ 新檔（2026-12-14，SPEC_R6 §5 (B)）：＝ v2，但影像不再重取樣到模擬 K，改為去畸變＋裁四角：
  K_new＝cv2.getOptimalNewCameraMatrix(K, dist, (W,H), alpha=0)（無黑邊）；管線經 wrap/w_realk.py＋camera_realk.py 讀 <run>/real_K.json。
  夾爪遮罩以單應 K實機·K_new⁻¹ 轉到新幾何；手臂 FK 用 K_new 渲染；valid 仍寫出並斷言全有影像。v1、v2 不動。
原說明：real_r6_to_pipeline_v2.py — ＝ v1，唯一差別：valid 遮罩改寫到 <run>/data/eval/real_valid/<場>/（v1 寫在拍照目錄，被 mobilesamv2 當影像處理，R6a-0 實測）。★ 新檔（2026-12-14）。v1 不動。
原說明：real_r6_to_pipeline.py — R6a：實機 12 視角照片 → 感知管線輸入格式（SPEC_R6_real_perception.md §1；使用者 12-14「好」）。★ 新檔。管線程式不改。
- 影像：cv2.initUndistortRectifyMap(K實機, dist, None, K模擬) 一次去畸變＋換成模擬針孔（srp/io/camera.py：fx＝W/(2tan(1.4746/2))、主點 (W/2,H/2)）。
  實機視角較窄 → 外圈無影像（黑）；另存 valid 遮罩（有影像的像素）供檢查。
- 位姿：T_world_cam＝Twb·fk(q)·X；Twb（world←DH base）＝Rz(−ψ)、平移 (0.35−d, 0, −TABLE_Z)，同 real_r5_radius_search_f1214b.py:77
  （場景中心＝板子 board_center_f1214b → world TARGET (0.35,0,0)、z 0＝桌面；模擬管線 world 的 TARGET 亦為 (0.35,0,0)，例 el90 相機 (0.35,0,0.65)）。
  轉 Webots body 慣例：R_body＝R_c2w·BODY_TO_OPENCV（camera.py：R_w2c＝B·R_body^T），rpy＝Rz·Ry·Rx。position＝光學中心（＝模擬 pose.json 的感測器位置）。
  檢查：由位姿重算 el/az 名稱須＝拍照 json 的 view 名稱，否則 raise。
- 剪影（取代管線步驟 2）：夾爪固定遮罩（去畸變實機 K 幾何）以單應 K實機·K模擬⁻¹ 重取樣到模擬 K（最近鄰）∪ 手臂 FK（不含夾爪）直接用模擬 K 渲染。
輸出（--run，已存在 raise）：<run>/data/captures_fast/multi_<g>/<scene>/view_*.png、view_*_pose.json、view_*_valid.png；
  <run>/data/eval/srp_arm_masks/<scene>/view_*_arm.png；<run>/r6_input_meta.json（provenance）。
用法：./real_r6_to_pipeline.py --session runs/r5/r5g --gripper-mask runs/r5/gripper_mask_open.png --run <E2E_RUN> --scene nb1_scene9001
"""
import argparse, datetime, glob, hashlib, json, math, socket, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_r5_arm_silhouette as V1  # noqa: E402
import real_r5_arm_final as AF  # noqa: E402
import real_plan_viewpoints_r5 as RV  # noqa: E402
cv2 = V1.cv2

HFOV_RAD = 1.4746
BODY_TO_OPENCV = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def k_sim(W, H):
    fx = W / (2.0 * math.tan(HFOV_RAD / 2.0)); return np.array([[fx, 0, W / 2.0], [0, fx, H / 2.0], [0, 0, 1.0]])


def rpy_of(R):   # R＝Rz(y)·Ry(p)·Rx(r)
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) < 1e-6:
        raise RuntimeError("rpy 奇異（pitch ±90°），需另處理")
    return math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])


def main():
    ap = argparse.ArgumentParser()
    for k in ("--session", "--gripper-mask", "--run", "--scene"):
        ap.add_argument(k, required=True)
    ap.add_argument("--board-center", default=str(HERE / "runs/r5/board_center_f1214b.json"))
    ap.add_argument("--calib", default=str(HERE / "runs/calib/current_3090_f1214b.json"))
    a = ap.parse_args()
    sd, run, sc = Path(a.session), Path(a.run).resolve(), a.scene
    if run.exists():
        raise FileExistsError(run)
    g = sc.split("_")[0]
    cap = run / "data/captures_fast" / f"multi_{g}" / sc; armd = run / "data/eval/srp_arm_masks" / sc
    BC = json.loads(Path(a.board_center).read_text()); CUR = json.loads(Path(a.calib).read_text())
    psi, d, tz = math.radians(BC["psi_deg"]), BC["d_m"], CUR["table"]["table_z_m"]
    c, s = math.cos(-psi), math.sin(-psi); Twb = np.eye(4); Twb[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; Twb[:3, 3] = [0.35 - d, 0, -tz]
    cb = np.array(BC["center_base_m"][:2], float)
    Twb2 = np.eye(4); Twb2[:3, :3] = np.diag([-1.0, -1.0, 1.0]); Twb2[:3, 3] = [0.35 + cb[0], cb[1], -tz]   # Rz(180)·cb＝−cb
    for T_ in (Twb, Twb2):
        pc = T_ @ np.array([cb[0], cb[1], 0.0, 1.0])
        if abs(pc[0] - 0.35) > 2e-3 or abs(pc[1]) > 2e-3:
            raise RuntimeError(f"板子中心沒送到 (0.35,0)：{pc[:2]}（d／ψ 與 center_base_m 不一致）")
    Rrel = Twb2 @ np.linalg.inv(Twb)
    if abs(Rrel[2, 2] - 1) > 1e-9 or abs(Rrel[0, 2]) + abs(Rrel[1, 2]) > 1e-9:
        raise RuntimeError("Twb2·Twb⁻¹ 不是純 z 旋轉")
    print(f"Twb2：底座在新世界 {Twb2[:3, 3].round(4).tolist()}；與 v3 世界差 {math.degrees(math.atan2(Rrel[1, 0], Rrel[0, 0])):.2f}°", flush=True)
    G = cv2.imread(a.gripper_mask, 0)
    if G is None:
        raise FileNotFoundError(a.gripper_mask)
    files = sorted(glob.glob(str(sd / "view_*.json")))
    if len(files) != 12:
        raise RuntimeError(f"{sd} 有 {len(files)} 個視角 json（應 12）")
    vald = run / "data/eval/real_valid" / sc
    cap.mkdir(parents=True); armd.mkdir(parents=True); vald.mkdir(parents=True); per = []; Kr0 = None
    for f in files:
        J = json.loads(Path(f).read_text()); bm = J["build_meta"]; nm = J["view"]
        Kr, D = np.array(bm["K"], float), np.array(bm["dist"], float)
        if Kr0 is None:
            Kr0 = Kr
        elif np.abs(Kr - Kr0).max() > 1e-9:
            raise RuntimeError("各視角 K 不同")
        if abs(bm["X_t"][0] - CUR["X_flange_cam"][0][3]) > 1e-6:
            raise RuntimeError(f"{nm}：拍照 X 與 --calib 不一致")
        img = cv2.imread(str(sd / J["image"])); H, W = img.shape[:2]; Ks = cv2.getOptimalNewCameraMatrix(Kr, D, (W, H), 0, (W, H))[0]
        m1, m2 = cv2.initUndistortRectifyMap(Kr, D, None, Ks, (W, H), cv2.CV_32FC1)
        out = cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.remap(np.full((H, W), 255, np.uint8), m1, m2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if (valid == 0).any():
            raise RuntimeError(f"{nm}：alpha=0 仍有 {(valid == 0).sum()} 個無影像像素")
        Hm = Kr @ np.linalg.inv(Ks)   # 新影像像素 → 去畸變（原 K）像素
        Gs = cv2.warpPerspective(G, Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0) > 127
        X = np.eye(4); X[:3, :3] = V1.rpy(bm["X_rpy"]); X[:3, 3] = bm["X_t"]; q = np.array(J["q_rad"])
        rng = np.random.default_rng(0)
        if not per:
            A, B = V1.solve_align(rng.uniform(-math.pi, math.pi, (200, 6)))
            pmax, pmed, amax = V1.align_residual(A, B, rng.uniform(-math.pi, math.pi, (200, 6)))
            if pmax > V1.ALIGN_MAX_MM or amax > V1.ALIGN_MAX_DEG:
                raise RuntimeError("座標對齊殘差超過門檻")
        arm = AF.render_arm_only(q, A @ V1.fk(q) @ X, Ks.tolist(), W, H)
        name2 = RV.el_az_name((Twb @ V1.fk(q) @ X)[:3, 3], RV.TARGET)   # 名稱檢查用 v3 世界
        Twc = Twb2 @ V1.fk(q) @ X
        if name2 != nm:
            raise RuntimeError(f"位姿重算名稱 {name2} ≠ 拍照名稱 {nm}")
        Rb = Twc[:3, :3] @ BODY_TO_OPENCV; r, p, y = rpy_of(Rb)
        pos = dict(zip("xyz", Twc[:3, 3].tolist()))
        pose = dict(capture_name=nm, camera=dict(position_m=pos, rotation_rpy_rad=dict(roll=r, pitch=p, yaw=y),
                                                 rotation_rpy_deg=dict(roll=math.degrees(r), pitch=math.degrees(p), yaw=math.degrees(y))),
                    joint_deg=[math.degrees(v) for v in q], files=dict(rgb=f"{nm}.png", depth_visualization=None, depth_raw_npy=None),
                    source=dict(real_json=str(Path(f).resolve()), real_json_sha=sha(f), script="llm_label/real_robot/real_r6_to_pipeline_v4.py"))
        cv2.imwrite(str(cap / f"{nm}.png"), out); cv2.imwrite(str(vald / f"{nm}_valid.png"), valid)
        (cap / f"{nm}_pose.json").write_text(json.dumps(pose, indent=2))
        am = ((arm | Gs).astype(np.uint8)) * 255; cv2.imwrite(str(armd / f"{nm}_arm.png"), am)
        per.append(dict(view=nm, cam_world=[round(v, 4) for v in Twc[:3, 3]], valid_frac=round(float((valid > 0).mean()), 4),
                        arm_fk_px=int(arm.sum()), gripper_px=int(Gs.sum()), image_sha=sha(sd / J["image"])))
        print(f"   {nm}：相機 world {per[-1]['cam_world']}、有影像 {per[-1]['valid_frac'] * 100:.1f}%、夾爪 {per[-1]['gripper_px']} px、手臂 FK {per[-1]['arm_fk_px']} px", flush=True)
    (run / "real_K.json").write_text(json.dumps(dict(K=Ks.tolist(), width=W, height=H, source="real_r6_to_pipeline_v4.py：getOptimalNewCameraMatrix alpha=0", K_real=Kr0.tolist(), dist=D.tolist()), indent=1))
    (run / "r6_input_meta.json").write_text(json.dumps(dict(
        script="llm_label/real_robot/real_r6_to_pipeline_v4.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R6_real_perception.md §1",
        built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(), session=str(sd), scene=sc,
        K_real=Kr0.tolist(), K_new=Ks.tolist(), real_K_json=str(run / "real_K.json"), Twb=Twb.tolist(), Twb2=Twb2.tolist(), base_world=Twb2[:3, 3].tolist(),
        board_center=a.board_center, board_center_sha=sha(a.board_center), calib=a.calib, calib_sha=sha(a.calib),
        gripper_mask=a.gripper_mask, gripper_mask_sha=sha(a.gripper_mask), views=per, argv=sys.argv), indent=1, ensure_ascii=False))
    print(f"→ {run}")


if __name__ == "__main__":
    main()
