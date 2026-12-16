#!/usr/bin/env python3
"""real_calib_solve_v2.py — （v2：加 --intr-set 選手眼用哪組內參；12-10 使用者尺量法蘭→鏡頭約 7.5 cm，〔手持〕內參得 6.7 cm、〔合併〕得 5.9 cm → 改用〔手持〕）R4 最終解算：內參＋手眼（法蘭→相機）＋桌面高度（SPEC_R4_handeye.md §9）。★ 新檔。純計算，手臂不動。
角點：一律從 png 重新偵測（不用拍照時存的 corners_px），兩法依序：findChessboardCornersSB(EXHAUSTIVE|ACCURACY) → 失敗再用
      findChessboardCorners(ADAPTIVE_THRESH|NORMALIZE_IMAGE)＋cornerSubPix(11×11)。
      理由：r4b 11 張中 SB 只找到 3 張，但板子都在畫面內（目視 grid）；舊法本機可找到其中 7 張（板子白格內有 ArUco 標記，SB 較易失敗＝推測）。
      內角點 (9,6) 一奇一偶 → 無 180° 歧義；另以「每張估出的板子 x 軸方向一致」檢查（不一致 raise）。
內參：calibrateCamera，資料＝--intr-imgs（手持）＋--he（手眼張），兩種都算（只手持／合併）並報 RMS。
手眼：cv2.calibrateHandEye 五法（TSAI/PARK/HORAUD/ANDREFF/DANIILIDIS；OpenCV 實作，論文未讀）；FK＝UR5e 標準 DH（同 real_calib_plan.py）。
  品質＝各張 T_base_board 的離散：位置 std（mm）、旋轉對平均的最大差（°）；並以留一張出去重算 X 的變化量當穩定度。
桌面高度＝板子平面在 base 的 z（板子平貼桌面；板厚未扣）。
輸出：--out json（已存在 raise）。
用法：python3 real_calib_solve.py --intr-imgs runs/calib/r4i/intr_*.png --he runs/calib/r4b/shot_*.json --square 0.027 --out runs/calib/r4b/solve.json
"""
import argparse
import datetime
import json
import socket
import sys
from pathlib import Path

import cv2
import numpy as np

PATTERN, W, H = (9, 6), 1280, 720
DH_D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
DH_A = [0, -0.425, -0.3922, 0, 0, 0]
DH_AL = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
METHODS = dict(TSAI=cv2.CALIB_HAND_EYE_TSAI, PARK=cv2.CALIB_HAND_EYE_PARK, HORAUD=cv2.CALIB_HAND_EYE_HORAUD,
               ANDREFF=cv2.CALIB_HAND_EYE_ANDREFF, DANIILIDIS=cv2.CALIB_HAND_EYE_DANIILIDIS)


def fk(q):
    T = np.eye(4)
    for i in range(6):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(DH_AL[i]), np.sin(DH_AL[i])
        T = T @ np.array([[ct, -st * ca, st * sa, DH_A[i] * ct], [st, ct * ca, -ct * sa, DH_A[i] * st], [0, sa, ca, DH_D[i]], [0, 0, 0, 1]])
    return T


def detect(png):
    g = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2GRAY)
    if g.shape != (H, W):
        raise RuntimeError(f"{png} 尺寸 {g.shape}")
    ok, c = cv2.findChessboardCornersSB(g, PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if ok:
        return np.asarray(c, np.float32).reshape(-1, 1, 2), "SB"
    ok, c = cv2.findChessboardCorners(g, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        c = cv2.cornerSubPix(g, np.asarray(c, np.float32).reshape(-1, 1, 2), (11, 11), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
        return c, "classic"
    return None, "none"


def rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intr-imgs", nargs="+", required=True); ap.add_argument("--he", nargs="+", required=True)
    ap.add_argument("--square", type=float, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--intr-set", choices=["手持", "手持＋手眼"], required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    objp = np.zeros((54, 3), np.float32); objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * a.square
    det = {}
    intr = []
    for p in a.intr_imgs:
        c, m = detect(p); det[p] = m
        if c is not None:
            intr.append(c)
    he = []
    for j in a.he:
        J = json.loads(Path(j).read_text()); png = Path(j).with_name(J["image"])
        c, m = detect(png); det[str(png)] = m
        if c is not None:
            he.append((j, c, np.array(J["q_rad"])))
    print(f"偵測：手持 {len(intr)}/{len(a.intr_imgs)}；手眼 {len(he)}/{len(a.he)}（" + ", ".join(f"{Path(k).name}:{v}" for k, v in det.items() if k.endswith('.png') and 'intr_' not in k) + "）")
    if len(he) < 5:
        raise RuntimeError(f"手眼可用 {len(he)} < 5")
    intr_res = {}
    for name, imgs in [("手持", intr), ("手持＋手眼", intr + [c for _, c, _ in he])]:
        rms, K, D, _, _ = cv2.calibrateCamera([objp] * len(imgs), imgs, (W, H), None, None)
        intr_res[name] = dict(rms_px=round(float(rms), 4), K=K.tolist(), dist=D.ravel().tolist(), n=len(imgs))
        print(f"內參〔{name}〕{len(imgs)} 張 RMS {rms:.3f} px；fx {K[0,0]:.1f} fy {K[1,1]:.1f} cx {K[0,2]:.1f} cy {K[1,2]:.1f}；dist {np.round(D.ravel(), 4).tolist()}")
    K = np.array(intr_res[a.intr_set]["K"]); D = np.array(intr_res[a.intr_set]["dist"])
    Tg, Tc, rep = [], [], []
    for j, c, q in he:
        ok, rv, tv = cv2.solvePnP(objp, c, K, D)
        pr = cv2.projectPoints(objp, rv, tv, K, D)[0]
        rep.append(float(np.sqrt(((pr - c) ** 2).sum(-1).mean())))
        C = np.eye(4); C[:3, :3] = cv2.Rodrigues(rv)[0]; C[:3, 3] = tv.ravel(); Tc.append(C); Tg.append(fk(q))
    res_he = {}
    for name, m in METHODS.items():
        try:
            R, t = cv2.calibrateHandEye([g[:3, :3] for g in Tg], [g[:3, 3] for g in Tg], [c[:3, :3] for c in Tc], [c[:3, 3] for c in Tc], method=m)
        except cv2.error as e:
            res_he[name] = dict(error=str(e).splitlines()[-1]); print(f"手眼 {name}：失敗 {res_he[name]['error']}"); continue
        X = np.eye(4); X[:3, :3] = R; X[:3, 3] = t.ravel()
        B = [g @ X @ c for g, c in zip(Tg, Tc)]
        P = np.array([b[:3, 3] for b in B]); Rm = B[0][:3, :3]
        xs = np.array([b[:3, 0] for b in B])
        if (xs @ xs.mean(0) < 0).any():
            raise RuntimeError(f"{name}：板子 x 軸方向不一致（角點順序翻轉？）")
        loo = []
        for i in range(len(Tg)):
            idx = [k for k in range(len(Tg)) if k != i]
            R2, t2 = cv2.calibrateHandEye([Tg[k][:3, :3] for k in idx], [Tg[k][:3, 3] for k in idx], [Tc[k][:3, :3] for k in idx], [Tc[k][:3, 3] for k in idx], method=m)
            loo.append((float(np.linalg.norm(t2.ravel() - t.ravel()) * 1000), rot_deg(R, R2)))
        res_he[name] = dict(X=X.tolist(), t_m=np.round(t.ravel(), 5).tolist(), rotvec_deg=np.round(np.degrees(cv2.Rodrigues(R)[0].ravel()), 3).tolist(),
                            board_pos_mean=np.round(P.mean(0), 5).tolist(), board_pos_std_mm=np.round(P.std(0) * 1000, 2).tolist(),
                            board_rot_maxdev_deg=round(max(rot_deg(Rm, b[:3, :3]) for b in B), 3),
                            table_z_m=round(float(P[:, 2].mean()), 5), loo_max_dt_mm=round(max(x for x, _ in loo), 2), loo_max_dR_deg=round(max(y for _, y in loo), 3))
        r = res_he[name]
        print(f"手眼 {name:10s} t {r['t_m']} 旋轉 {r['rotvec_deg']}° | 板位置 std {r['board_pos_std_mm']} mm、旋轉最大差 {r['board_rot_maxdev_deg']}° | 桌面 z {r['table_z_m']} m | 留一 Δt≤{r['loo_max_dt_mm']} mm ΔR≤{r['loo_max_dR_deg']}°")
    res = dict(intrinsics=intr_res, intr_used=a.intr_set, pnp_rms_px=np.round(rep, 3).tolist(), detect=det, he_views=[j for j, _, _ in he], handeye=res_he,
               build_meta=dict(script="llm_label/real_robot/real_calib_solve_v2.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R4_handeye.md",
                               built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(), opencv=cv2.__version__,
                               square_m=a.square, pattern=PATTERN, dh=dict(d=DH_D, a=DH_A), argv=sys.argv))
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"PnP 重投影（手眼各張）{np.round(rep, 2).tolist()} px → {out}")


if __name__ == "__main__":
    main()
