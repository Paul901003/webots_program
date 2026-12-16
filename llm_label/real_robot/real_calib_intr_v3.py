#!/usr/bin/env python3
"""real_calib_intr.py — R4 A 段：D435i 彩色內參（SPEC_R4_handeye.md §7；使用者 2026-12-10「好」＝先做 A 再重規劃 B）。★ 新檔。
手臂不動；使用者手持板子在相機前移動／傾斜。
  capture：即時預覽（/dev/video4 1280×720），按 s 存一張（只在該張偵測到 (9,6) 角點時才存），按 q 結束。
           畫面上累積畫出已存的角點位置（看畫面哪裡還沒覆蓋）。存 intr_<k>.png＋intr_<k>.json（角點）。
  solve  ：讀 intr_*.json，cv2.calibrateCamera（板子方格邊長 --square，預設 0.027 m＝使用者尺量 10 格 27 cm、7 格 19 cm），
           輸出 K、畸變（k1,k2,p1,p2,k3）、整體 RMS 重投影誤差（px）、每張誤差 → calib/<session>/intrinsics.json（已存在 raise）。
v3（12-10）：r4i 實測 findChessboardCornersSB 回傳角點形狀不是 (N,1,2)，v2 的 p[0][0] IndexError（由 traceback 推得角點陣列是 2 維；同樣呼叫在 real_calib_sweep 卻是 (N,1,2)，差異原因未查），且發生在 imwrite 之後 → 留下沒有 json 的 intr_01.png（intr_00 推測同因，v1 那次的 traceback 沒看到）。改為先 reshape(-1,2)、檢查 54 點、算完座標才寫 png。
v2（12-10）：編號改為「現有 intr_* 最大號＋1」（v1 只數 json，r4i 留下只有 png 沒有 json 的 intr_00 時會撞號 raise；成因未查明）。
偵測：findChessboardCornersSB (9,6)，EXHAUSTIVE|ACCURACY（同 real_calib_shot_v2）。
用法（3090 主機）：python3 real_calib_intr.py capture --session r4i ；python3 real_calib_intr.py solve --session r4i
"""
import argparse
import datetime
import json
import socket
import sys
from pathlib import Path

import cv2
import numpy as np

DEV, W, H, PATTERN = "/dev/video4", 1280, 720, (9, 6)
ROOT = Path(__file__).resolve().parent / "runs" / "calib"


def capture(od):
    cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (W, H):
        raise RuntimeError("解析度設定失敗")
    idx = [int(p.stem.split("_")[1]) for p in od.glob("intr_*.*")]
    k = max(idx) + 1 if idx else 0; saved = []
    for p in sorted(od.glob("intr_*.png")):
        if not p.with_suffix(".json").exists():
            print(f"⚠ {p.name} 沒有對應 json（不完整，solve 不會用到），新照片從 intr_{k:02d} 開始", flush=True)
    for js in sorted(od.glob("intr_*.json")):
        saved += json.loads(js.read_text())["corners_px"]
    i = 0; found = False; c = None; msg = ""
    while True:
        ok, img = cap.read()
        if not ok:
            raise RuntimeError("讀不到影像")
        if i % 5 == 0:
            found, c = cv2.findChessboardCornersSB(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), PATTERN)
        vis = img.copy()
        for x, y in saved:
            cv2.circle(vis, (int(x), int(y)), 3, (255, 0, 255), -1)
        if found:
            cv2.drawChessboardCorners(vis, PATTERN, c, True)
        cv2.putText(vis, f"saved {k}  {'found' if found else 'NOT found'}  s=save q=quit  {msg}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("R4 intrinsics", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            f2, c2 = cv2.findChessboardCornersSB(g, PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
            if not f2:
                msg = "this frame not found, not saved"
            else:
                png = od / f"intr_{k:02d}.png"; js = od / f"intr_{k:02d}.json"
                if js.exists() or png.exists():
                    raise FileExistsError(js)
                c2 = np.asarray(c2, np.float64).reshape(-1, 2)
                if c2.shape[0] != PATTERN[0] * PATTERN[1]:
                    raise RuntimeError(f"角點數 {c2.shape[0]} ≠ {PATTERN[0] * PATTERN[1]}")
                pts = [[round(float(x), 3), round(float(y), 3)] for x, y in c2]
                cv2.imwrite(str(png), img)
                js.write_text(json.dumps(dict(corners_px=pts, image=png.name, image_wh=[W, H], pattern=PATTERN,
                                              built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
                                              script="llm_label/real_robot/real_calib_intr_v3.py"), ensure_ascii=False))
                saved += pts; k += 1; msg = f"saved {png.name}"
                print(msg, flush=True)
        i += 1
    cap.release(); cv2.destroyAllWindows()
    print(f"共 {k} 張", flush=True)


def solve(od, square):
    out = od / "intrinsics.json"
    if out.exists():
        raise FileExistsError(out)
    files = sorted(od.glob("intr_*.json"))
    if len(files) < 10:
        raise RuntimeError(f"只有 {len(files)} 張，至少要 10 張")
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * square
    obj, img = [], []
    for f in files:
        obj.append(objp); img.append(np.array(json.loads(f.read_text())["corners_px"], np.float32).reshape(-1, 1, 2))
    rms, K, dist, rv, tv = cv2.calibrateCamera(obj, img, (W, H), None, None)
    per = []
    for o, i2, r, t in zip(obj, img, rv, tv):
        pr, _ = cv2.projectPoints(o, r, t, K, dist)
        per.append(round(float(np.sqrt(((pr - i2) ** 2).sum(-1).mean())), 4))
    res = dict(K=K.tolist(), dist=dist.ravel().tolist(), rms_px=round(float(rms), 4), per_view_rms_px=dict(zip([f.name for f in files], per)),
               n_views=len(files), image_wh=[W, H], square_m=square, pattern=PATTERN,
               hfov_deg=round(float(2 * np.degrees(np.arctan(W / 2 / K[0, 0]))), 2), vfov_deg=round(float(2 * np.degrees(np.arctan(H / 2 / K[1, 1]))), 2),
               build_meta=dict(script="llm_label/real_robot/real_calib_intr_v3.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R4_handeye.md",
                               built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(), argv=sys.argv))
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"RMS {res['rms_px']} px（{len(files)} 張）；fx {K[0,0]:.1f} fy {K[1,1]:.1f} cx {K[0,2]:.1f} cy {K[1,2]:.1f}；"
          f"HFOV {res['hfov_deg']}° VFOV {res['vfov_deg']}°；dist {[round(x, 4) for x in res['dist']]}")
    print(f"每張最大 {max(per)} px；→ {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["capture", "solve"])
    ap.add_argument("--session", required=True)
    ap.add_argument("--square", type=float, default=0.027)
    a = ap.parse_args()
    od = ROOT / a.session; od.mkdir(parents=True, exist_ok=True)
    capture(od) if a.mode == "capture" else solve(od, a.square)


if __name__ == "__main__":
    main()
