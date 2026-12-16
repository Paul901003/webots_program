#!/usr/bin/env python3
"""real_calib_plan_v2.py — R4-2 第二輪：v1（real_calib_plan.py）＋「板子落在畫面左右邊緣」的姿勢，讓同一輪也補足內參邊緣（使用者 2026-12-10「好」：板子擺著一次做完）。★ 新檔，v1 不動。
v2 加：EDGE 姿勢＝相機在 (H, tilt 15° phi 90/270) 三個基準位姿上，繞相機自身 y 軸（影像垂直軸）轉 α，α＝atan((u_板中心 − u_目標)/fx)，
      u_目標＝EDGE_U（左 260、右 1020 px），一次算出不迭代；之後同 v1 篩選（角點全在畫面內留 20 px 等）。
純計算（本機或 3090 皆可，需 OpenCV），手臂不動。
輸入：
  --intr   內參 json（real_calib_intr_v3.py solve 產）
  --he     粗手眼用的拍照 json 列表（found=True 的才用；同一次板子不動）→ cv2.calibrateHandEye PARK 得粗 X（法蘭→相機）
  --hshot  板子重新擺好後、在起點 H 拍的一張（real_calib_shot_v2）→ 以粗 X 得板子在 base 的位置（板子中心＝(9,6) 角點中心）
姿勢：相機在 H 的位姿繞「過板子中心的水平軸」轉 tilt（15°、25°），軸方位 phi＝0、60、…、300°，再繞相機光軸 roll ±ROLL°（交錯）；
      共 12 個。IK：UR5e 標準 DH（與 e2e/模擬相同參數）數值解，從 H 出發（取最近解），殘差 > 1e-6 raise。
篩選：預測 54 角點全在畫面內留 20 px、相機高於板子 0.25 m、各關節相對 H 變化 ≤ MAX_DQ°；不合格的列出並排除（不替換，不逐格試）。
輸出：--out plan json（X、板子中心、每姿勢 q_deg、預測角點範圍、排除原因），已存在 raise。
FK：UR5e 標準 DH（d1 .1625、a2 −.425、a3 −.3922、d4 .1333、d5 .0997、d6 .0996）；控制器有自己的運動學校正（ur_robot_driver 報校正不符），兩者差未量。
用法：python3 real_calib_plan_v2.py --intr runs/calib/r4i/intrinsics.json --he runs/calib/r4/shot_1*.json --hshot runs/calib/r4b/shot_30.json --out runs/calib/r4b/plan.json
"""
import argparse
import datetime
import json
import socket
import sys
from pathlib import Path

import cv2
import numpy as np

DH_D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
DH_A = [0, -0.425, -0.3922, 0, 0, 0]
DH_AL = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
PATTERN, W, H = (9, 6), 1280, 720
TILTS, PHIS, ROLL, MAX_DQ, MARGIN, MIN_HEIGHT = (15, 25), range(0, 360, 60), 15, 45.0, 20, 0.25
EDGE_U = (260, 1020)


def fk(q):
    T = np.eye(4)
    for i in range(6):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(DH_AL[i]), np.sin(DH_AL[i])
        T = T @ np.array([[ct, -st * ca, st * sa, DH_A[i] * ct], [st, ct * ca, -ct * sa, DH_A[i] * st], [0, sa, ca, DH_D[i]], [0, 0, 0, 1]])
    return T


def ik(Tt, q0):
    q = np.array(q0, float)
    for _ in range(300):
        T = fk(q)
        e = np.concatenate([Tt[:3, 3] - T[:3, 3], 0.5 * sum(np.cross(T[:3, i], Tt[:3, i]) for i in range(3))])
        if np.linalg.norm(e) < 1e-10:
            break
        J = np.zeros((6, 6))
        for i in range(6):
            dq = np.zeros(6); dq[i] = 1e-7; T2 = fk(q + dq)
            J[:3, i] = (T2[:3, 3] - T[:3, 3]) / 1e-7
            dR = T2[:3, :3] @ T[:3, :3].T; J[3:, i] = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2e-7
        q = q + np.linalg.solve(J.T @ J + 1e-9 * np.eye(6), J.T @ e)
    return q, float(np.linalg.norm(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intr", required=True); ap.add_argument("--he", nargs="+", required=True)
    ap.add_argument("--hshot", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    I = json.loads(Path(a.intr).read_text()); K, D = np.array(I["K"]), np.array(I["dist"]); sq = I["square_m"]
    objp = np.zeros((54, 3)); objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * sq

    def pnp(j):
        c = np.array(j["corners_px"], float).reshape(-1, 1, 2)
        ok, rv, tv = cv2.solvePnP(objp, c, K, D)
        if not ok:
            raise RuntimeError("solvePnP 失敗")
        C = np.eye(4); C[:3, :3] = cv2.Rodrigues(rv)[0]; C[:3, 3] = tv.ravel(); return C

    used = [f for f in a.he if json.loads(Path(f).read_text())["found"]]
    if len(used) < 3:
        raise RuntimeError(f"粗手眼可用張數 {len(used)} < 3")
    Tg = [fk(np.array(json.loads(Path(f).read_text())["q_rad"])) for f in used]
    Tc = [pnp(json.loads(Path(f).read_text())) for f in used]
    R, t = cv2.calibrateHandEye([g[:3, :3] for g in Tg], [g[:3, 3] for g in Tg], [c[:3, :3] for c in Tc], [c[:3, 3] for c in Tc],
                                method=cv2.CALIB_HAND_EYE_PARK)
    X = np.eye(4); X[:3, :3] = R; X[:3, 3] = t.ravel()
    hp = [(g @ X @ c)[:3, 3] for g, c in zip(Tg, Tc)]
    hj = json.loads(Path(a.hshot).read_text())
    if not hj["found"]:
        raise RuntimeError("hshot 沒找到板子")
    qH = np.array(hj["q_rad"]); Tboard = fk(qH) @ X @ pnp(hj)
    ctr = Tboard[:3, :3] @ np.array([(PATTERN[0] - 1) / 2 * sq, (PATTERN[1] - 1) / 2 * sq, 0]) + Tboard[:3, 3]
    TcH = fk(qH) @ X
    pts_b = (Tboard @ np.c_[objp, np.ones(54)].T)
    plan, rej = [], []
    for ti in TILTS:
        for k, phi in enumerate(PHIS):
            ax = np.array([np.cos(np.radians(phi)), np.sin(np.radians(phi)), 0.0])
            Rr = cv2.Rodrigues(ax * np.radians(ti))[0]
            Tn = np.eye(4); Tn[:3, :3] = Rr @ TcH[:3, :3]; Tn[:3, 3] = ctr + Rr @ (TcH[:3, 3] - ctr)
            rl = ROLL * (1 if k % 2 else -1)
            Tn[:3, :3] = cv2.Rodrigues(Tn[:3, 2] * np.radians(rl))[0] @ Tn[:3, :3]
            q, err = ik(Tn @ np.linalg.inv(X), qH)
            if err > 1e-6:
                raise RuntimeError(f"IK 不收斂 tilt {ti} phi {phi}：{err}")
            Tcam = fk(q) @ X
            pc = np.linalg.inv(Tcam) @ pts_b
            px = cv2.projectPoints(pc[:3].T, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
            dq = np.degrees(q - qH)
            why = []
            if not ((px[:, 0] > MARGIN).all() and (px[:, 0] < W - MARGIN).all() and (px[:, 1] > MARGIN).all() and (px[:, 1] < H - MARGIN).all()):
                why.append("角點出畫面")
            if Tcam[2, 3] - ctr[2] < MIN_HEIGHT:
                why.append("相機太低")
            if np.abs(dq).max() > MAX_DQ:
                why.append(f"關節變化 {np.abs(dq).max():.1f}° > {MAX_DQ}")
            row = dict(tag=f"tilt{ti} phi{phi} roll{rl}", tilt=ti, phi=phi, roll=rl, q_deg=np.round(np.degrees(q), 4).tolist(), dq_deg=np.round(dq, 2).tolist(), ik_err=err,
                       cam_height_above_board=round(float(Tcam[2, 3] - ctr[2]), 4),
                       px_x=[round(float(px[:, 0].min()), 1), round(float(px[:, 0].max()), 1)], px_y=[round(float(px[:, 1].min()), 1), round(float(px[:, 1].max()), 1)])
            (rej if why else plan).append(dict(row, reject=why) if why else row)
    def cam_rows(Tn, tag):
        q, err = ik(Tn @ np.linalg.inv(X), qH)
        if err > 1e-6:
            raise RuntimeError(f"IK 不收斂 {tag}：{err}")
        Tcam = fk(q) @ X
        pc = np.linalg.inv(Tcam) @ pts_b
        px = cv2.projectPoints(pc[:3].T, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
        dq = np.degrees(q - qH); why = []
        if not ((px[:, 0] > MARGIN).all() and (px[:, 0] < W - MARGIN).all() and (px[:, 1] > MARGIN).all() and (px[:, 1] < H - MARGIN).all()):
            why.append("角點出畫面")
        if Tcam[2, 3] - ctr[2] < MIN_HEIGHT:
            why.append("相機太低")
        if np.abs(dq).max() > MAX_DQ:
            why.append(f"關節變化 {np.abs(dq).max():.1f}° > {MAX_DQ}")
        row = dict(tag=tag, q_deg=np.round(np.degrees(q), 4).tolist(), dq_deg=np.round(dq, 2).tolist(), ik_err=err,
                   cam_height_above_board=round(float(Tcam[2, 3] - ctr[2]), 4),
                   px_x=[round(float(px[:, 0].min()), 1), round(float(px[:, 0].max()), 1)], px_y=[round(float(px[:, 1].min()), 1), round(float(px[:, 1].max()), 1)])
        (rej if why else plan).append(dict(row, reject=why) if why else row)

    bases = [("H", TcH)]
    for phi in (90, 270):
        Rr = cv2.Rodrigues(np.array([np.cos(np.radians(phi)), np.sin(np.radians(phi)), 0.0]) * np.radians(15))[0]
        Tb = np.eye(4); Tb[:3, :3] = Rr @ TcH[:3, :3]; Tb[:3, 3] = ctr + Rr @ (TcH[:3, 3] - ctr); bases.append((f"tilt15 phi{phi}", Tb))
    for bname, Tb in bases:
        pcen = np.linalg.inv(Tb) @ np.r_[ctr, 1]
        uc = K[0, 0] * pcen[0] / pcen[2] + K[0, 2]
        for ut in EDGE_U:
            al = np.arctan((uc - ut) / K[0, 0])
            Ry = cv2.Rodrigues(Tb[:3, 1] * al)[0]
            Tn = Tb.copy(); Tn[:3, :3] = Ry @ Tb[:3, :3]
            cam_rows(Tn, f"edge {bname} u→{ut} yaw {np.degrees(al):+.1f}°")

    res = dict(X_flange_cam=X.tolist(), X_method="PARK", he_shots=used, he_board_pos_std_mm=np.round(np.std(hp, 0) * 1000, 2).tolist(),
               hshot=a.hshot, board_center_base=np.round(ctr, 5).tolist(), board_T_base=Tboard.tolist(), H_deg=np.round(np.degrees(qH), 4).tolist(),
               plan=plan, rejected=rej,
               build_meta=dict(script="llm_label/real_robot/real_calib_plan_v2.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R4_handeye.md",
                               built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(), intr=a.intr,
                               tilts=TILTS, phis=list(PHIS), roll=ROLL, max_dq=MAX_DQ, edge_u=EDGE_U, margin_px=MARGIN, min_height=MIN_HEIGHT, dh=dict(d=DH_D, a=DH_A), argv=sys.argv))
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"粗 X 平移 {np.round(X[:3, 3], 4)}；粗手眼 {len(used)} 張，板子位置 std {res['he_board_pos_std_mm']} mm")
    print(f"板子中心（base）{res['board_center_base']}；可用 {len(plan)} 個、排除 {len(rej)} 個")
    for r in plan:
        print(f"  {r['tag']}：最大關節變化 {max(abs(x) for x in r['dq_deg']):.1f}°，角點 x {r['px_x']} y {r['px_y']}")
    for r in rej:
        print(f"  排除 {r['tag']}：{r['reject']}")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
