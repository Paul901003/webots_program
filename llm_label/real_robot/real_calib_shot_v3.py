#!/usr/bin/env python3
"""real_calib_shot_v3.py — （v3：角點先 reshape，避免 OpenCV 4.5.4 SB 回傳形狀不一的 IndexError）R4-1／R4-2：拍一張標定板並記錄當下手臂狀態（SPEC_R4_handeye.md §2、§7；使用者 2026-12-10「手眼標定」）。★ 新檔。
手臂不動：只讀 30003（q_actual bytes 252:300、TCP bytes 444:492，同 real_jog_urscript_v2.read_q 的封包讀法）＋相機拍一張。
- 相機：D435i 彩色＝/dev/video4（R4-0b 實測：三通道平均不同；video2 三通道相同＝紅外）。OpenCV V4L2，設 1280×720（＝模擬拍攝解析度），
  讀回實際寬高不符就 raise；先丟 30 張讓自動曝光穩定。不用深度。
- 板子（v2）：shot_01 實拍為 ChArUco 板 7×10 方格 → 內角點 (9,6)；v1 的 (10,6) 偵測不到、(9,6) 舊法與 SB 皆可。改用 findChessboardCornersSB（ACCURACY，不再 cornerSubPix）。方格邊長待尺量。
- 拍照前後各讀一次關節，兩次差 > 0.01° 就 raise（手臂在動時不可拍）。
輸出：llm_label/real_robot/runs/calib/<session>/shot_<k>.png、shot_<k>_corners.png（畫角點）、shot_<k>.json（已存在 raise）。
用法（3090 主機）：python3 real_calib_shot_v3.py --session r4 --k 0
"""
import os
import argparse
import datetime
import json
import math
import socket
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

UR_IP = os.environ.get("UR_IP") or sys.exit("請先設定環境變數 UR_IP（手臂控制器 IP），例如：UR_IP=<ip> python3 ...")
PORT = 30003
DEV = "/dev/video4"
W, H = 1280, 720
PATTERN = (9, 6)
SQUARE_M = None   # 待使用者尺量；解算時再給
OUT_ROOT = Path(__file__).resolve().parent / "runs" / "calib"


def read_state():
    with socket.create_connection((UR_IP, PORT), timeout=5) as s:
        b = b""
        while len(b) < 4:
            b += s.recv(4 - len(b))
        n = struct.unpack("!i", b)[0]
        while len(b) < n:
            c = s.recv(n - len(b))
            if not c:
                raise RuntimeError("30003 連線中斷")
            b += c
    return list(struct.unpack("!6d", b[252:300])), list(struct.unpack("!6d", b[444:492])), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--k", type=int, required=True)
    a = ap.parse_args()
    od = OUT_ROOT / a.session
    od.mkdir(parents=True, exist_ok=True)
    js = od / f"shot_{a.k:02d}.json"
    if js.exists():
        raise FileExistsError(js)
    q1, tcp1, n = read_state()
    cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"打不開 {DEV}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    rw, rh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (rw, rh) != (W, H):
        cap.release(); raise RuntimeError(f"解析度設定失敗：要 {W}x{H}，實際 {rw}x{rh}")
    for _ in range(30):
        cap.read()
    ok, img = cap.read(); cap.release()
    if not ok or img.shape[:2] != (H, W):
        raise RuntimeError(f"讀不到影像或尺寸不符：{None if not ok else img.shape}")
    q2, tcp2, _ = read_state()
    dq = max(abs(math.degrees(x - y)) for x, y in zip(q1, q2))
    if dq > 0.01:
        raise RuntimeError(f"拍照期間關節變了 {dq:.4f}°")
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(g, PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if False:
        corners = cv2.cornerSubPix(g, corners, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
    vis = img.copy(); cv2.drawChessboardCorners(vis, PATTERN, np.asarray(corners, np.float32).reshape(-1, 1, 2) if corners is not None else np.zeros((0, 1, 2), np.float32), found)
    png = od / f"shot_{a.k:02d}.png"; cv2.imwrite(str(png), img); cv2.imwrite(str(od / f"shot_{a.k:02d}_corners.png"), vis)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    rec = dict(found=bool(found), n_corners=0 if corners is None else int(len(corners)),
               corners_px=None if not found else [[round(float(x), 3), round(float(y), 3)] for x, y in np.asarray(corners, np.float64).reshape(-1, 2)],
               q_rad=q1, q_deg=[round(math.degrees(x), 4) for x in q1], tcp=tcp1, dq_during_deg=round(dq, 5), sharpness_lapvar=round(sharp, 1),
               image=png.name, image_wh=[W, H],
               build_meta=dict(script="llm_label/real_robot/real_calib_shot_v3.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R4_handeye.md",
                               built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(), dev=DEV, pattern=PATTERN,
                               square_m=SQUARE_M, ur_ip=UR_IP, packet_len=n, argv=sys.argv))
    js.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(f"板子{'找到' if found else '沒找到'}，角點 {rec['n_corners']}/{PATTERN[0] * PATTERN[1]}，清晰度 {rec['sharpness_lapvar']}，關節 {rec['q_deg']}，TCP {[round(x, 4) for x in tcp1]}")
    print(f"→ {js}；看圖：{od / f'shot_{a.k:02d}_corners.png'}")
    sys.exit(0 if found else 1)


if __name__ == "__main__":
    main()
