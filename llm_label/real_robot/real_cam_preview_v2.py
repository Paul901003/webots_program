#!/usr/bin/env python3
"""real_cam_preview_v2.py — （v2：角點先 reshape(-1,2)；v1 在 3090 OpenCV 4.5.4 上 SB 回傳 2 維陣列時 c[:,0,0] IndexError）R4：即時預覽 D435i 彩色（/dev/video4，1280×720），畫中心十字與板子角點，方便把標定板擺到畫面中央。★ 新檔。
手臂不動、不存檔。按 q 結束。偵測同 real_calib_shot_v2（findChessboardCornersSB，內角點 (9,6)）；為了流暢每 5 張偵測一次。
用法（3090 主機）：python3 real_cam_preview_v2.py
"""
import cv2
import numpy as np

DEV, W, H, PATTERN = "/dev/video4", 1280, 720, (9, 6)

cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
if (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (W, H):
    raise RuntimeError("解析度設定失敗")
i = 0; found = False; c = None
while True:
    ok, img = cap.read()
    if not ok:
        raise RuntimeError("讀不到影像")
    if i % 5 == 0:
        found, c = cv2.findChessboardCornersSB(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), PATTERN)
    vis = img.copy()
    cv2.line(vis, (W // 2, 0), (W // 2, H), (0, 0, 255), 1); cv2.line(vis, (0, H // 2), (W, H // 2), (0, 0, 255), 1)
    if found:
        c2 = np.asarray(c, np.float32).reshape(-1, 1, 2)
        cv2.drawChessboardCorners(vis, PATTERN, c2, True)
        cx, cy = c2[:, 0, 0].mean(), c2[:, 0, 1].mean()
        msg = f"found  board center offset x {cx - W / 2:+.0f}px y {cy - H / 2:+.0f}px  span y {c2[:, 0, 1].max() - c2[:, 0, 1].min():.0f}px"
    else:
        msg = "NOT found"
    cv2.putText(vis, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if found else (0, 0, 255), 2)
    cv2.imshow("R4 preview (q to quit)", vis)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    i += 1
cap.release(); cv2.destroyAllWindows()
