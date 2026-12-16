#!/usr/bin/env python3
"""real_calib_auto_v6.py — v6（12-14）：f1214b 未通過（四法差 411.9 mm／180°）。逐張查角點順序：classic 偵測的 shot_03/05/07 第 0 點在板子另一角（順序整個反過來＝板子索引轉 180°），
  其餘 12 張一致 → 這 3 張算出的板子位姿差 180°，手眼解壞掉。
  改：解之前統一角點順序——以 H 照片的板子位姿 Tb0、目前 X0、各張 FK 預測角點像素；原順序與反轉順序取與預測平均距離小者；
  兩者都 > ORDER_MAX_PX 則該張 c＝None（不用）。每張結果寫進紀錄 order_fix。其餘不變。v5 不動。
原說明：real_calib_auto_v5.py — v5（12-14）：底座已退一圈，HOME 改為 [−44.39,−98,90,−82,−90,0]（SPEC_R5 §9）；v4 起點檢查寫死底座 305° → 新 HOME 下必 raise。
  改：(1) 起點檢查的 HOME 由 --home 給（預設新 HOME），判準不變（手肘>0、手腕2<0、底座差<90°）；
  (2) 桌面檢查（real_safe_home.check）的相機點改用本次的 X0（v4 用 capture_v2 寫死的舊 X）。其餘不變。v4 不動。
原說明：real_calib_auto_v4.py — v4（12-10）：f1210c 規劃時數值 IK 在 tilt25 phi180 roll15 不收斂（殘差 7.5e-4）→ v3 直接 raise（手臂沒動）。
  改：(1) 姿勢 IK 改用解析 IK（ur_ik_analytic.ik8），只留與 HOME 同構型的解（手肘>0、手腕2<0），底座/手腕3 換到離 H 最近的圈，取與 H 差最小者；無解 → 列入排除（不 raise）。
  (2) 每個姿勢加 FK 桌面檢查（real_safe_home.check：從 H 關節內插到該姿勢 200 點、各部位最低 ≥ 0.10 m）；不過 → 排除。
  (3) --plan-only：只拍 H、印出規劃（每個姿勢的關節、各軸相對 H 轉角、最低點）後結束，手臂不動。v3 不動。
原說明：real_calib_auto_v3.py — v3（12-10）：f1210b 起點（Freedrive 找的）落在 HOME 鏡像構型（手肘 −91°、手腕2 +93°、底座差 >90°），標定姿勢沿用該構型、中途撞到旁邊物體。
  改：(1) 起點 H 必須與 HOME [305,−90,90,−90,−90,0] 同構型（手肘 > 0、手腕2 < 0、底座差 < 90°，同 real_safe_home_v3）否則 raise；
  (2) 每個規劃姿勢也檢查同構型，不同就列入 rejected（不去）。起點請用 real_look_down.py。v2 不動。
原說明：real_calib_auto_v2.py — v2（12-10）：f1210a 4 個邊緣姿勢全部偵測不到——規劃只檢查「內角點」留 20 px，外圈一格（~70 px）出畫面。
  改：畫面範圍檢查改用板子外框（內角點往外推一格＝OUTER 4 點）留 MARGIN；邊緣姿勢轉角改為解「外框邊緣＝MARGIN+EDGE_PAD」（割線法 ≤ 5 次，非逐格試）。v1 不動。
（v1 12-10 改：check 模式經離線實測分不出支架移動〔SPEC §11〕→ 停用，每次實驗前一律跑 full）實機自動標定：手眼（法蘭→相機）＋桌面平面；含每次實驗前的快速檢查（SPEC_R4_handeye.md §11；使用者 2026-12-10「要標定」）。★ 新檔。
⚠ 含實驗室 IP（經 real_jog_urscript_v2）：只在本機 commit，不 push。

兩個模式（板子平放在桌上、起點 H 看得到整塊板子；板子在一次執行中不可動）：
  full  ：支架動過／check 不過時跑。H 拍一張 → 用目前 X 算板子位置 → 規劃姿勢（相機繞板子中心傾斜 15°/25°×6 方位＋ roll ±15°；
          另加「板子落在畫面左右邊緣」：目標中心 u＝邊距＋實測板寬一半，繞相機垂直軸一次算出轉角）→ 第一個姿勢按 Enter，其餘自動 →
          回 H → 解手眼（內參固定）＋桌面 → 品質門檻 → 寫 history/calib_<時間>.json，通過才更新 current.json。
  check ：每次實驗前跑。H 拍一張＋自動走 2 個傾斜 25° 姿勢（取彼此相對轉角最大的一對）→ 用目前 X 算三張的板子位置 →
          三張彼此最大差 ≤ CHECK_POS_MM／CHECK_ROT_DEG 判通過（與板子擺哪裡無關：X 錯了不同姿勢算出的板子位置就會散開）；
          同時量桌面高度（每次都量，寫進 check 紀錄；通過時一併更新 current.json 的桌面）。
  兩模式都可加 --offline <shot json...>：不動手臂，改讀已拍好的照片（測試／重算用；第一張當 H）。

角點：SB(EXHAUSTIVE|ACCURACY) → 失敗用 findChessboardCorners(ADAPTIVE|NORMALIZE)＋cornerSubPix(11)（r4b：SB 3/11、補後 10/11）。
內參：固定讀 --intr（預設 runs/calib/r4i/intrinsics.json＝手持 21 張；§10 依尺量定案）。手眼：cv2.calibrateHandEye TSAI/PARK/HORAUD/DANIILIDIS
  （ANDREFF r4b 發散不用；OpenCV 實作，論文未讀），採 PARK；FK＝UR5e 標準 DH（非控制器校正值，差未量）。
桌面：各張板子座標系在 base 的位姿；板面高度＝角點原點 z 平均（板面＝角點所在平面）；桌面 z＝板面 z − 板厚（--thickness，使用者量 0.009 m）；
  傾斜＝板子法向與 base z 夾角。⚠ 使用者尺量「板頂高於底座 >1 cm」，r4b 標定得 0.75 cm → 有 ≥ 2.5 mm 未解釋差（§10）。
full 品質門檻（不過 → 不更新 current，raise）：可用張數 ≥ MIN_VIEWS；四法平移彼此差 ≤ AGREE_MM、旋轉 ≤ AGREE_DEG；
  各張板子位置 std 每軸 ≤ STD_MM；PnP 重投影中位數 ≤ REPROJ_PX。門檻依 r4b 實測（std ≤ 1.35 mm、四法差 ≤ 0.3 mm、重投影 0.36–0.52 px）放寬約 2–3 倍。
輸出（llm_label/real_robot/runs/calib/）：<session>/shot_<k>.png/.json；history/<mode>_<時間>.json（不覆蓋）；current.json（指向最新通過的標定，舊的留在 history）。
用法（3090）：
  python3 real_calib_auto_v2.py full  --session f1210a
  （本機測試）python3 real_calib_auto_v2.py full --session t --offline runs/calib/r4b/shot_30.json runs/calib/r4b/shot_4*.json runs/calib/r4b/shot_50.json --no-update
"""
import argparse
import datetime
import json
import math
import shutil
import socket
import sys
import time
from pathlib import Path

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ur_ik_analytic as IK  # noqa: E402
import real_safe_home as SH  # noqa: E402

HERE = Path(__file__).resolve().parent
CALIB = HERE / "runs" / "calib"
DEV, W, H, PATTERN = "/dev/video4", 1280, 720, (9, 6)
DH_D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
DH_A = [0, -0.425, -0.3922, 0, 0, 0]
DH_AL = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
TILTS, PHIS, ROLL, MAX_DQ, MARGIN, MIN_HEIGHT, EDGE_PAD = (15, 25), range(0, 360, 60), 15, 45.0, 20, 0.25, 40
METHODS = dict(TSAI=cv2.CALIB_HAND_EYE_TSAI, PARK=cv2.CALIB_HAND_EYE_PARK, HORAUD=cv2.CALIB_HAND_EYE_HORAUD, DANIILIDIS=cv2.CALIB_HAND_EYE_DANIILIDIS)
MIN_VIEWS, AGREE_MM, AGREE_DEG, STD_MM, REPROJ_PX = 8, 1.0, 0.5, 3.0, 1.0
CHECK_POS_MM, CHECK_ROT_DEG = 4.0, 1.0
ORDER_MAX_PX = 80.0   # 預測角點與偵測角點平均距離上限（X0 誤差約 cm 級 → 數十 px 內）   # 依 r4b offline 檢查實測後定（SPEC §11）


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


def rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def detect(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCornersSB(g, PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if ok:
        return np.asarray(c, np.float32).reshape(-1, 1, 2), "SB"
    ok, c = cv2.findChessboardCorners(g, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        c = cv2.cornerSubPix(g, np.asarray(c, np.float32).reshape(-1, 1, 2), (11, 11), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
        return c, "classic"
    return None, "none"


class Ctx:
    def __init__(self, intr_path):
        I = json.loads(Path(intr_path).read_text())
        self.K, self.D, self.sq = np.array(I["K"]), np.array(I["dist"]), float(I["square_m"])
        self.objp = np.zeros((54, 3), np.float32); self.objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * self.sq
        self.intr_path = str(intr_path)

    def pnp(self, c):
        ok, rv, tv = cv2.solvePnP(self.objp, c, self.K, self.D)
        if not ok:
            raise RuntimeError("solvePnP 失敗")
        pr = cv2.projectPoints(self.objp, rv, tv, self.K, self.D)[0]
        C = np.eye(4); C[:3, :3] = cv2.Rodrigues(rv)[0]; C[:3, 3] = tv.ravel()
        return C, float(np.sqrt(((pr - c) ** 2).sum(-1).mean()))

    def project(self, Tcam, pts_b):
        pc = np.linalg.inv(Tcam) @ pts_b
        return cv2.projectPoints(pc[:3].T.astype(np.float64), np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(-1, 2)


# ---------- 取像：實機或 offline ----------
class Robot:
    def __init__(self, session):
        sys.path.insert(0, str(HERE))
        import real_jog_urscript_v2 as U
        self.U = U; U.A, U.V, U.TIMEOUT_S = 0.3, 0.3, 60.0
        self.od = CALIB / session; self.od.mkdir(parents=True, exist_ok=True)
        if any(self.od.glob("shot_*.json")):
            raise FileExistsError(f"{self.od} 已有拍攝，請換 --session")
        self.cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        if (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (W, H):
            raise RuntimeError("解析度設定失敗")
        for _ in range(30):
            self.cap.read()
        self.k = 0; self.first_move = True

    def q(self):
        return np.array(self.U.read_q()[0])

    def move(self, q_rad, tag):
        print(f"== 移動 {tag}：→ {[round(math.degrees(v), 2) for v in q_rad]}", flush=True)
        if self.first_move:
            input("第一個姿勢：確認方向正確後按 Enter，之後全部自動執行（Ctrl-C 取消，急停在手邊）…\n"); self.first_move = False
        r = self.U.move_and_wait([float(v) for v in q_rad], None)
        if not r["ok"]:
            self.U.send_script("stopj(1.0)\n")
            raise RuntimeError(f"{tag} 未到位：{ {x: y for x, y in r.items() if x not in ('traj', 'script')} }")
        time.sleep(0.5)

    def shot(self, tag):
        q1 = self.q()
        for _ in range(10):
            self.cap.read()
        ok, img = self.cap.read(); q2 = self.q()
        if not ok or img.shape[:2] != (H, W):
            raise RuntimeError("讀不到影像")
        dq = float(np.degrees(np.abs(q1 - q2)).max())
        if dq > 0.01:
            raise RuntimeError(f"拍照期間關節變了 {dq:.4f}°")
        c, how = detect(img)
        png = self.od / f"shot_{self.k:02d}.png"; cv2.imwrite(str(png), img)
        rec = dict(tag=tag, found=c is not None, detector=how, corners_px=None if c is None else np.round(c.reshape(-1, 2).astype(float), 3).tolist(),
                   q_rad=q1.tolist(), q_deg=np.round(np.degrees(q1), 4).tolist(), image=png.name, image_wh=[W, H], dq_during_deg=round(dq, 5),
                   build_meta=dict(script="llm_label/real_robot/real_calib_auto_v6.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                                   host=socket.gethostname(), dev=DEV, pattern=PATTERN))
        js = self.od / f"shot_{self.k:02d}.json"; js.write_text(json.dumps(rec, indent=1, ensure_ascii=False)); self.k += 1
        print(f"   拍照 {js.name}：板子{'找到（' + how + '）' if c is not None else '沒找到'}", flush=True)
        return dict(json=str(js), tag=tag, q=q1, c=c, how=how)

    def close(self):
        self.cap.release()


class Offline:
    def __init__(self, files):
        self.files = list(files); self.i = 0

    def q(self):
        return np.array(json.loads(Path(self.files[0]).read_text())["q_rad"])

    def move(self, q_rad, tag):
        pass

    def shot(self, tag):
        j = self.files[self.i]; self.i += 1
        J = json.loads(Path(j).read_text()); c, how = detect(cv2.imread(str(Path(j).with_name(J["image"]))))
        print(f"   [offline] {Path(j).name}：{how}", flush=True)
        return dict(json=j, tag=J.get("tag", Path(j).stem), q=np.array(J["q_rad"]), c=c, how=how)

    def close(self):
        pass


# ---------- 規劃 ----------
def plan_poses(ctx, X, qH, Tboard):
    ctr = Tboard[:3, :3] @ np.array([(PATTERN[0] - 1) / 2 * ctx.sq, (PATTERN[1] - 1) / 2 * ctx.sq, 0]) + Tboard[:3, 3]
    TcH = fk(qH) @ X; pts_b = Tboard @ np.c_[ctx.objp, np.ones(54)].T
    s = ctx.sq; ox = [-s, PATTERN[0] * s]; oy = [-s, PATTERN[1] * s]
    outer_b = Tboard @ np.array([[x, y, 0, 1] for x in ox for y in oy], float).T
    plan, rej = [], []

    def add(Tn, tag):
        Tt = Tn @ np.linalg.inv(X); cands = []
        for s_ in IK.ik8(Tt):
            s_ = np.array(s_, float)
            for j in (0, 5):
                s_[j] += 2 * math.pi * round((qH[j] - s_[j]) / (2 * math.pi))
            if s_[2] > 0 and s_[4] < 0 and np.abs(fk(s_) - Tt).max() < 1e-6:
                cands.append(s_)
        if not cands:
            rej.append(dict(tag=tag, reject=["無同構型 IK 解"])); return
        q = min(cands, key=lambda s_: float(np.abs(s_ - qH).max()))
        Tcam = fk(q) @ X; px = ctx.project(Tcam, outer_b); dq = np.degrees(q - qH); why = []
        okz, whyz, infoz = SH.check([(np.array(qH, float), q)])
        if not okz:
            why.append(f"桌面檢查不過：{whyz}")
        if (np.linalg.inv(Tcam) @ outer_b)[2].min() <= 0:
            raise RuntimeError(f"{tag}：板子在相機後方")
        if not ((px[:, 0] > MARGIN).all() and (px[:, 0] < W - MARGIN).all() and (px[:, 1] > MARGIN).all() and (px[:, 1] < H - MARGIN).all()):
            why.append("角點出畫面")
        if Tcam[2, 3] - ctr[2] < MIN_HEIGHT:
            why.append("相機太低")
        if np.abs(dq).max() > MAX_DQ:
            why.append(f"關節變化 {np.abs(dq).max():.1f}° > {MAX_DQ}")
        row = dict(tag=tag, q=q, dq_max=round(float(np.abs(dq).max()), 1), lowest_m=(infoz or {}).get("lowest_m"), px_x=[round(float(px[:, 0].min())), round(float(px[:, 0].max()))],
                   px_y=[round(float(px[:, 1].min())), round(float(px[:, 1].max()))])
        (rej if why else plan).append(dict(row, reject=why) if why else row)

    def tilted(ti, phi):
        Rr = cv2.Rodrigues(np.array([np.cos(np.radians(phi)), np.sin(np.radians(phi)), 0.0]) * np.radians(ti))[0]
        T = np.eye(4); T[:3, :3] = Rr @ TcH[:3, :3]; T[:3, 3] = ctr + Rr @ (TcH[:3, 3] - ctr); return T

    for ti in TILTS:
        for k, phi in enumerate(PHIS):
            T = tilted(ti, phi); rl = ROLL * (1 if k % 2 else -1)
            T[:3, :3] = cv2.Rodrigues(T[:3, 2] * np.radians(rl))[0] @ T[:3, :3]
            add(T, f"tilt{ti} phi{phi} roll{rl}")
    def yawed(Tb, al):
        T = Tb.copy(); T[:3, :3] = cv2.Rodrigues(Tb[:3, 1] * al)[0] @ Tb[:3, :3]; return T

    for bname, Tb in [("H", TcH), ("tilt15 phi90", tilted(15, 90)), ("tilt15 phi270", tilted(15, 270))]:
        for side in ("左", "右"):
            ut = MARGIN + EDGE_PAD if side == "左" else W - MARGIN - EDGE_PAD
            f = (lambda al: ctx.project(yawed(Tb, al), outer_b)[:, 0].min() - ut) if side == "左" else (lambda al: ctx.project(yawed(Tb, al), outer_b)[:, 0].max() - ut)
            a0, a1 = 0.0, math.radians(15 if side == "左" else -15); f0, f1 = f(a0), f(a1)
            for _ in range(5):
                if abs(f1) < 2 or f1 == f0:
                    break
                a0, a1, f0 = a1, a1 - f1 * (a1 - a0) / (f1 - f0), f1; f1 = f(a1)
            if abs(f1) >= 2:
                rej.append(dict(tag=f"edge {bname} {side}", reject=[f"轉角解不收斂（外框差 {f1:.0f} px）"])); continue
            add(yawed(Tb, a1), f"edge {bname} {side} 外框→{ut} yaw {math.degrees(a1):+.1f}°")
    return plan, rej, ctr


# ---------- 解算 ----------
def board_poses(ctx, X, shots):
    B, rep = [], []
    for s in shots:
        C, e = ctx.pnp(s["c"]); B.append(fk(s["q"]) @ X @ C); rep.append(e)
    return B, rep


def table_from(B, thickness):
    P = np.array([b[:3, 3] for b in B]); nz = np.array([b[:3, 2] for b in B])
    n = nz.mean(0); n = n / np.linalg.norm(n); n = n if n[2] > 0 else -n
    top = float(P[:, 2].mean())
    return dict(board_top_z_m=round(top, 5), table_z_m=round(top - thickness, 5), thickness_m=thickness,
                normal_base=np.round(n, 5).tolist(), tilt_deg=round(math.degrees(math.acos(min(1.0, abs(n[2])))), 3),
                board_top_z_spread_mm=round(float((P[:, 2].max() - P[:, 2].min()) * 1000), 2))


def solve(ctx, shots, thickness):
    good = [s for s in shots if s["c"] is not None]
    if len(good) < MIN_VIEWS:
        raise RuntimeError(f"可用張數 {len(good)} < {MIN_VIEWS}")
    Tg = [fk(s["q"]) for s in good]; Tc = [ctx.pnp(s["c"])[0] for s in good]
    res = {}
    for name, m in METHODS.items():
        R, t = cv2.calibrateHandEye([g[:3, :3] for g in Tg], [g[:3, 3] for g in Tg], [c[:3, :3] for c in Tc], [c[:3, 3] for c in Tc], method=m)
        X = np.eye(4); X[:3, :3] = R; X[:3, 3] = t.ravel(); res[name] = X
    names = list(res); agree_mm = max(np.linalg.norm(res[a][:3, 3] - res[b][:3, 3]) * 1000 for a in names for b in names)
    agree_deg = max(rot_deg(res[a][:3, :3], res[b][:3, :3]) for a in names for b in names)
    X = res["PARK"]; B, rep = board_poses(ctx, X, good)
    P = np.array([b[:3, 3] for b in B]); std = P.std(0) * 1000
    q = dict(n_views=len(good), n_shots=len(shots), agree_mm=round(float(agree_mm), 3), agree_deg=round(agree_deg, 3),
             board_pos_std_mm=np.round(std, 2).tolist(), board_rot_maxdev_deg=round(max(rot_deg(B[0][:3, :3], b[:3, :3]) for b in B), 3),
             reproj_px=np.round(rep, 3).tolist(), reproj_median_px=round(float(np.median(rep)), 3))
    fails = []
    if agree_mm > AGREE_MM or agree_deg > AGREE_DEG:
        fails.append(f"四法不一致 {agree_mm:.2f} mm／{agree_deg:.2f}°")
    if (std > STD_MM).any():
        fails.append(f"板子位置 std {np.round(std, 2).tolist()} mm > {STD_MM}")
    if np.median(rep) > REPROJ_PX:
        fails.append(f"重投影中位數 {np.median(rep):.2f} px > {REPROJ_PX}")
    return X, q, table_from(B, thickness), fails, {k: v.tolist() for k, v in res.items()}


def check(ctx, X, shots, thickness):
    good = [s for s in shots if s["c"] is not None]
    if len(good) < 3:
        raise RuntimeError(f"check 可用張數 {len(good)} < 3（{[s['how'] for s in shots]}）")
    B, rep = board_poses(ctx, X, good)
    P = np.array([b[:3, 3] for b in B])
    dpos = max(np.linalg.norm(P[i] - P[j]) for i in range(len(P)) for j in range(len(P))) * 1000
    drot = max(rot_deg(B[i][:3, :3], B[j][:3, :3]) for i in range(len(B)) for j in range(len(B)))
    ok = dpos <= CHECK_POS_MM and drot <= CHECK_ROT_DEG
    return ok, dict(max_pos_diff_mm=round(float(dpos), 2), max_rot_diff_deg=round(drot, 3), reproj_px=np.round(rep, 3).tolist(),
                    thr_pos_mm=CHECK_POS_MM, thr_rot_deg=CHECK_ROT_DEG), table_from(B, thickness)


# ---------- 主流程 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["full"]); ap.add_argument("--session", required=True)
    ap.add_argument("--current", default=str(CALIB / "current.json"))
    ap.add_argument("--intr", default=None, help="預設讀 current.json 記的內參；沒有 current 時必給")
    ap.add_argument("--x-init", default=None, help="沒有 current.json 時的起始 X 來源（solve json，取 handeye.PARK.X）")
    ap.add_argument("--thickness", type=float, default=None, help="板厚 m；預設沿用 current.json")
    ap.add_argument("--offline", nargs="+", default=None); ap.add_argument("--no-update", action="store_true")
    ap.add_argument("--hist-dir", default=str(CALIB / "history")); ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--home", type=float, nargs=6, default=[-44.39, -98.0, 90.0, -82.0, -90.0, 0.0], help="HOME（度）；起點須同構型")
    a = ap.parse_args()
    cur_p = Path(a.current); cur = json.loads(cur_p.read_text()) if cur_p.exists() else None
    if cur is None and (a.intr is None or a.x_init is None or a.thickness is None):
        raise RuntimeError("沒有 current.json：第一次要給 --intr --x-init --thickness")
    ctx = Ctx(a.intr or cur["intr_path"])
    X0 = np.array(cur["X_flange_cam"]) if cur and not a.x_init else np.array(json.loads(Path(a.x_init).read_text())["handeye"]["PARK"]["X"])
    thick = a.thickness if a.thickness is not None else cur["table"]["thickness_m"]
    src = Offline(a.offline) if a.offline else Robot(a.session)
    SH.X = X0   # 桌面檢查的相機點用本次 X
    hist = Path(a.hist_dir); hist.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    rec = dict(mode=a.mode, session=a.session, offline=a.offline, X_prev=X0.tolist(), current_prev=str(cur_p) if cur else None,
               build_meta=dict(script="llm_label/real_robot/real_calib_auto_v6.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R4_handeye.md",
                               built=stamp, host=socket.gethostname(), opencv=cv2.__version__, intr=ctx.intr_path, square_m=ctx.sq,
                               dh=dict(d=DH_D, a=DH_A), thresholds=dict(MIN_VIEWS=MIN_VIEWS, AGREE_MM=AGREE_MM, AGREE_DEG=AGREE_DEG, STD_MM=STD_MM,
                               REPROJ_PX=REPROJ_PX, CHECK_POS_MM=CHECK_POS_MM, CHECK_ROT_DEG=CHECK_ROT_DEG), argv=sys.argv))
    shots = []; qH = src.q(); passed = False
    homeP = float(a.home[0])
    if not (qH[2] > 0 and qH[4] < 0 and abs(math.degrees(qH[0]) - homeP) < 90):
        raise RuntimeError(f"起點不是 HOME 構型（HOME 底座 {homeP}°）{np.round(np.degrees(qH), 2).tolist()}：先 real_safe_home_v4.py --home ...，再 real_look_down_v3.py")
    try:
        s0 = src.shot("H"); shots.append(s0)
        if s0["c"] is None:
            raise RuntimeError("起點 H 看不到整塊板子：請把板子移進畫面（可用 real_cam_preview_v2.py）")
        Tb0 = fk(qH) @ X0 @ ctx.pnp(s0["c"])[0]
        plan, rej, ctr = plan_poses(ctx, X0, qH, Tb0)
        print(f"板子中心（base）{np.round(ctr, 4).tolist()}；可用姿勢 {len(plan)}、排除 {len(rej)}")
        for r in rej:
            print(f"   排除 {r['tag']}：{r['reject']}")
        for p in plan:
            print(f"   姿勢 {p['tag']}：關節 {np.round(np.degrees(p['q']), 1).tolist()}；相對 H 轉 {np.round(np.degrees(p['q'] - qH), 1).tolist()}；最低點 {p['lowest_m']} m")
        if a.plan_only:
            print("（--plan-only：只規劃不動）"); rec["plan_only"] = True
            rec["plan"] = [dict(tag=p["tag"], q_deg=np.round(np.degrees(p["q"]), 4).tolist()) for p in plan]; rec["rejected"] = [dict(tag=r["tag"], reject=r["reject"]) for r in rej]
            raise SystemExit(0)
        if a.mode == "check":
            t25 = [p for p in plan if p["tag"].startswith("tilt25")] or [p for p in plan if p["tag"].startswith("tilt")]
            pair = max(((p, r) for p in t25 for r in t25 if p is not r), key=lambda pr: rot_deg(fk(pr[0]["q"])[:3, :3], fk(pr[1]["q"])[:3, :3]))
            plan = list(pair)
        rec["plan"] = [dict(tag=p["tag"], q_deg=np.round(np.degrees(p["q"]), 4).tolist(), dq_max=p["dq_max"], px_x=p["px_x"], px_y=p["px_y"]) for p in plan]
        rec["rejected"] = [dict(tag=r["tag"], reject=r["reject"]) for r in rej]
        if a.offline:
            for _ in range(len(a.offline) - 1):
                shots.append(src.shot("offline"))
        else:
            for p in plan:
                src.move(p["q"], p["tag"]); shots.append(src.shot(p["tag"]))
            print("== 回到起點 H（自動）", flush=True); src.move(qH, "回 H")
        objh = np.c_[ctx.objp, np.ones(54)].T; fix = []
        for s in shots[1:]:
            if s["c"] is None:
                continue
            pred = ctx.project(fk(s["q"]) @ X0, Tb0 @ objh); c2 = s["c"].reshape(-1, 2)
            e_keep = float(np.linalg.norm(c2 - pred, axis=1).mean()); e_flip = float(np.linalg.norm(c2[::-1] - pred, axis=1).mean())
            flip = e_flip < e_keep; e = min(e_keep, e_flip)
            if flip:
                s["c"] = np.ascontiguousarray(s["c"][::-1])
            if e > ORDER_MAX_PX:
                s["c"] = None
            fix.append(dict(tag=s["tag"], detector=s["how"], err_keep_px=round(e_keep, 1), err_flip_px=round(e_flip, 1), flipped=flip, dropped=e > ORDER_MAX_PX))
            print(f"   角點順序 {s['tag'][:30]}（{s['how']}）：原 {e_keep:.1f} px／反轉 {e_flip:.1f} px → {'反轉' if flip else '原順序'}{'；誤差過大不用' if e > ORDER_MAX_PX else ''}", flush=True)
        rec["order_fix"] = fix
        rec["shots"] = [dict(json=s["json"], tag=s["tag"], detector=s["how"]) for s in shots]
        if a.mode == "full":
            X, q, table, fails, allX = solve(ctx, shots, thick)
            rec.update(X_flange_cam=X.tolist(), X_methods=allX, quality=q, table=table, fails=fails,
                       change_vs_prev=dict(dt_mm=round(float(np.linalg.norm(X[:3, 3] - X0[:3, 3]) * 1000), 2), dR_deg=round(rot_deg(X[:3, :3], X0[:3, :3]), 3)))
            passed = not fails
            print(f"手眼 X 平移 {np.round(X[:3, 3], 4).tolist()} m（與前次差 {rec['change_vs_prev']['dt_mm']} mm／{rec['change_vs_prev']['dR_deg']}°）")
            print(f"品質：{q['n_views']}/{q['n_shots']} 張；四法差 {q['agree_mm']} mm／{q['agree_deg']}°；板子位置 std {q['board_pos_std_mm']} mm；重投影中位 {q['reproj_median_px']} px")
        else:
            ok, q, table = check(ctx, X0, shots, thick)
            rec.update(X_flange_cam=X0.tolist(), quality=q, table=table, fails=[] if ok else [f"三張板子位置最大差 {q['max_pos_diff_mm']} mm／{q['max_rot_diff_deg']}° 超過門檻"])
            passed = ok
            print(f"檢查：三張板子位置最大差 {q['max_pos_diff_mm']} mm（門檻 {CHECK_POS_MM}）、方向 {q['max_rot_diff_deg']}°（門檻 {CHECK_ROT_DEG}）")
        print(f"桌面：板面 z {table['board_top_z_m'] * 100:.2f} cm、桌面 z {table['table_z_m'] * 100:.2f} cm（板厚 {thick * 100:.1f} cm）、傾斜 {table['tilt_deg']}°"
              + (f"；前次桌面 {cur['table']['table_z_m'] * 100:.2f} cm" if cur else ""))
    except (Exception, KeyboardInterrupt) as ex:
        rec["error"] = f"{type(ex).__name__}: {ex}"; print(f"[FAIL] {rec['error']}", flush=True)
    finally:
        src.close()
        rec["passed"] = passed
        hp = hist / f"{a.mode}_{stamp}.json"
        if hp.exists():
            raise FileExistsError(hp)
        hp.write_text(json.dumps(rec, indent=1, ensure_ascii=False)); print(f"→ 紀錄 {hp}")
    if passed and not a.no_update:
        new = dict(X_flange_cam=rec["X_flange_cam"], intr_path=ctx.intr_path, K=ctx.K.tolist(), dist=ctx.D.ravel().tolist(), square_m=ctx.sq,
                   table=rec["table"], X_from=str(hp) if a.mode == "full" else (cur or {}).get("X_from", a.x_init), table_from=str(hp), updated=stamp)
        if cur_p.exists():
            shutil.copy(cur_p, hist / f"current_before_{stamp}.json")
        cur_p.write_text(json.dumps(new, indent=1, ensure_ascii=False)); print(f"→ 已更新 {cur_p}")
    elif not passed:
        print("✗ 未通過：current.json 不更新。" + ("請跑 full。" if a.mode == "check" else "看上面原因。"))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
