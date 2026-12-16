#!/usr/bin/env python3
"""real_calib_sweep.py — R4-2：手臂依固定清單換 12 個姿勢，每個姿勢拍一張標定板（SPEC_R4_handeye.md §2、§7）。★ 新檔。
- 起點 H＝執行當下的關節角；12 個姿勢＝H 加上 OFFSETS（只動 wrist_1/2/3，小角度；固定清單，不逐格掃描，不依結果調整）。
  理由：手眼標定需要相機繞不同軸旋轉；手腕三軸轉動時相機位移小，板子較不會出畫面。
- 送法：real_jog_urscript_v2（URScript movej，a=v=0.3，到位＝六軸差 < 0.1° 連續 5 次；逾時 60 s 送 stopj）。每段前等 Enter。
- 拍照：/dev/video4 1280×720，相機全程開著，到位後等 0.5 s 再丟 10 張取新影像；拍照前後關節差 > 0.01° 就 raise。
  偵測同 real_calib_shot_v2（findChessboardCornersSB (9,6)）；沒找到的姿勢照樣存檔並標 found=False（解算時排除、報數量）。
- 最後回到 H（同樣等 Enter）。
輸出：llm_label/real_robot/runs/calib/<session>/shot_<k>.png/.json，k 從 --k0 起（任一已存在就 raise）；sweep_<k0>.json 摘要。
⚠ 含實驗室 IP（經 v2）：只在本機 commit，不 push。
用法（3090 主機）：python3 real_calib_sweep.py --session r4 --k0 10
"""
import argparse
import datetime
import json
import math
import socket
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_jog_urscript_v2 as U  # noqa: E402

DEV, W, H_PX, PATTERN = "/dev/video4", 1280, 720, (9, 6)
# [pan, shoulder, elbow, wrist1, wrist2, wrist3] 度
# 角度依 shot_02 估：板子縱向占 483/720 px、上下各剩約 118 px（置中後）；以 D435 規格 fx≈931 px（待內參確認）估相機距板 ≈0.42 m，
# 傾斜 5° 約移 80 px → wrist_1/2 用 ±5°（±4° 組合），wrist_3 ±15°。角度小會降低旋轉估計精度（解算後看離散度）。
OFFSETS = [
    [0, 0, 0, 0, 0, 15], [0, 0, 0, 0, 0, -15],
    [0, 0, 0, 0, 5, 0], [0, 0, 0, 0, -5, 0],
    [0, 0, 0, 5, 0, 0], [0, 0, 0, -5, 0, 0],
    [0, 0, 0, 4, 4, 0], [0, 0, 0, -4, -4, 0],
    [0, 0, 0, 4, -4, 0], [0, 0, 0, -4, 4, 0],
    [0, 0, 0, 4, 0, 15], [0, 0, 0, 0, -4, -15],
]


def grab(cap):
    for _ in range(10):
        cap.read()
    ok, img = cap.read()
    if not ok or img.shape[:2] != (H_PX, W):
        raise RuntimeError("讀不到影像或尺寸不符")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--k0", type=int, required=True)
    a = ap.parse_args()
    U.A, U.V, U.TIMEOUT_S = 0.3, 0.3, 60.0
    od = U.OUT_DIR / "calib" / a.session
    od.mkdir(parents=True, exist_ok=True)
    ks = list(range(a.k0, a.k0 + len(OFFSETS)))
    for k in ks:
        if (od / f"shot_{k:02d}.json").exists():
            raise FileExistsError(od / f"shot_{k:02d}.json")
    summ = od / f"sweep_{a.k0:02d}.json"
    if summ.exists():
        raise FileExistsError(summ)
    cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H_PX)
    if (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (W, H_PX):
        raise RuntimeError("解析度設定失敗")
    hq, _ = U.read_q(); hd = [math.degrees(x) for x in hq]
    print(f"起點 H（度）{[round(v, 2) for v in hd]}", flush=True)
    rows = []; ok_all = False
    try:
        for k, off in zip(ks, OFFSETS):
            tgt = [h + o for h, o in zip(hd, off)]
            print(f"== 姿勢 k={k}：偏移 {off}", flush=True)
            input("按 Enter 送出（Ctrl-C 取消）…\n")
            r = U.move_and_wait([math.radians(v) for v in tgt], None)
            if not r["ok"]:
                raise RuntimeError(f"k={k} 未到位：{ {x: y for x, y in r.items() if x not in ('traj', 'script')} }")
            time.sleep(0.5)
            q1, _ = U.read_q(); img = grab(cap); q2, _ = U.read_q()
            dq = max(abs(math.degrees(x - y)) for x, y in zip(q1, q2))
            if dq > 0.01:
                raise RuntimeError(f"拍照期間關節變了 {dq:.4f}°")
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            found, c = cv2.findChessboardCornersSB(g, PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
            png = od / f"shot_{k:02d}.png"; cv2.imwrite(str(png), img)
            if found:
                vis = img.copy(); cv2.drawChessboardCorners(vis, PATTERN, c, True); cv2.imwrite(str(od / f"shot_{k:02d}_corners.png"), vis)
            rec = dict(found=bool(found), n_corners=0 if not found else int(len(c)),
                       corners_px=None if not found else [[round(float(p[0][0]), 3), round(float(p[0][1]), 3)] for p in c],
                       q_rad=q1, q_deg=[round(math.degrees(x), 4) for x in q1], offset_deg=off, dq_during_deg=round(dq, 5),
                       image=png.name, image_wh=[W, H_PX], move=dict(t_exec=r["t_exec"], end_err_deg=r["end_err_deg"]),
                       build_meta=dict(script="llm_label/real_robot/real_calib_sweep.py", uses="real_jog_urscript_v2.py",
                                       spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R4_handeye.md",
                                       built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
                                       dev=DEV, pattern=PATTERN, a=U.A, v=U.V, argv=sys.argv))
            (od / f"shot_{k:02d}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
            rows.append(dict(k=k, found=bool(found), offset=off))
            print(f"   到位 {r['t_exec']} s、誤差 {r['end_err_deg']}°；板子{'找到' if found else '沒找到'}", flush=True)
        print("== 回到起點 H", flush=True)
        input("按 Enter 送出（Ctrl-C 取消）…\n")
        r = U.move_and_wait(hq, None)
        if not r["ok"]:
            raise RuntimeError("回起點未到位")
        ok_all = True
    except (Exception, KeyboardInterrupt) as ex:
        print(f"[FAIL] {type(ex).__name__}: {ex}", flush=True); rows.append(dict(error=f"{type(ex).__name__}: {ex}"))
    finally:
        cap.release()
        nf = sum(1 for x in rows if x.get("found"))
        summ.write_text(json.dumps(dict(ok=ok_all, n_found=nf, n_poses=len(OFFSETS), H_deg=hd, rows=rows,
                                        built=datetime.datetime.now().isoformat(timespec="seconds")), indent=1, ensure_ascii=False))
        print(f"→ {summ}（ok={ok_all}，找到 {nf}/{len(OFFSETS)}）", flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
