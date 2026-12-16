#!/usr/bin/env python3
"""real_intr_from_calib_shots.py — 用手眼標定已拍的照片解內參（Zhang 法，cv2.calibrateCameraExtended）。★ 新檔（2026-12-14；使用者「可以先用剛剛拍的照片算？」）
- 輸入：runs/calib/<session>/shot_*.json（corners_px＋同名 png）；可多個 session（內參與支架無關，可合併）。
- 角點順序：用板子圖案判斷（不用 X）——第 0 點外側方格應比第 53 點外側方格亮（SPEC_R4 §14 實測 27/27 張成立）；反了就把 54 點順序整個反轉。
  亮暗差 < MIN_CONTRAST 視為無法判斷 → raise（不猜）。
- 模型：k1、k2（k3 固定 0、無切向）；起點＝出廠 K。⚠ 這批照片是為手眼設計的（板子只在畫面中段＋左右邊緣，上下角沒覆蓋），不是為內參設計 → 結果只能當暫用值。
- 輸出：--out（不覆蓋已存在檔）：K、dist、square_m、rms、標準差、各 session 張數、畫面覆蓋（角點落在 4×4 格的格數）、每張是否反轉。
用法：python3 real_intr_from_calib_shots.py --sessions f1210h f1214b --out runs/calib/intr_f1210h_f1214b.json
"""
import argparse, datetime, glob, json, socket, sys
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PATTERN, SQ, W, H = (9, 6), 0.027, 1280, 720
MIN_CONTRAST = 5.0


def outer_val(g, c, a, b, d1, d2):
    p = c[a, b] + 0.5 * d1 + 0.5 * d2; x, y = int(round(p[0])), int(round(p[1]))
    return float(g[y - 2:y + 3, x - 2:x + 3].mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sessions", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k0", default=str(HERE / "runs/calib/d435_factory_intrinsics.json")); a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    objp = np.zeros((54, 3), np.float32); objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * SQ
    O, I, per = [], [], []
    for s in a.sessions:
        for f in sorted(glob.glob(str(HERE / f"runs/calib/{s}/shot_*.json"))):
            J = json.loads(Path(f).read_text())
            if not J.get("corners_px"):
                continue
            c = np.array(J["corners_px"], np.float32).reshape(6, 9, 2)
            g = cv2.imread(str(Path(f).with_name(J["image"])), 0).astype(float)
            v0 = outer_val(g, c, 0, 0, c[0, 0] - c[0, 1], c[0, 0] - c[1, 0]); v53 = outer_val(g, c, 5, 8, c[5, 8] - c[5, 7], c[5, 8] - c[4, 8])
            if abs(v0 - v53) < MIN_CONTRAST:
                raise RuntimeError(f"{f}：亮暗差 {v0:.0f}/{v53:.0f} 太小，無法判斷角點順序")
            flip = v0 < v53; cc = c.reshape(-1, 1, 2)
            if flip:
                cc = np.ascontiguousarray(cc[::-1])
            O.append(objp); I.append(cc); per.append(dict(session=s, shot=Path(f).name, detector=J.get("detector"), v0=round(v0, 1), v53=round(v53, 1), flipped=bool(flip)))
    K0 = np.array(json.loads(Path(a.k0).read_text())["K"], float)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    rms, K, D, rv, tv, stdI, stdE, perr = cv2.calibrateCameraExtended(O, I, (W, H), K0.copy(), np.zeros(5), flags=flags)
    pts = np.concatenate([x.reshape(-1, 2) for x in I]); cells = {(int(min(3, p[0] // (W / 4))), int(min(3, p[1] // (H / 4)))) for p in pts}
    rec = dict(K=K.tolist(), dist=D.ravel().tolist(), square_m=SQ, image_wh=[W, H], rms_px=round(float(rms), 4),
               std=dict(fx=round(float(stdI[0]), 2), fy=round(float(stdI[1]), 2), cx=round(float(stdI[2]), 2), cy=round(float(stdI[3]), 2), k1=round(float(stdI[4]), 4), k2=round(float(stdI[5]), 4)),
               n_views=len(O), coverage_cells_4x4=len(cells), per_view_rms_px=np.round(np.asarray(perr).ravel(), 3).tolist(), views=per,
               note="手眼用照片（非為內參設計：上下角未覆蓋）→ 暫用值",
               build_meta=dict(script="llm_label/real_robot/real_intr_from_calib_shots.py", spec="llm_label/experiments/e2e_single_session_20261209/SPEC_R4_handeye.md §14",
                               built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(), opencv=cv2.__version__, sessions=a.sessions,
                               k0=a.k0, model="k1k2（k3=0、無切向）", argv=sys.argv))
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(f"n={len(O)}（反轉 {sum(p['flipped'] for p in per)} 張）rms {rms:.3f} px；fx {K[0, 0]:.1f}±{rec['std']['fx']} fy {K[1, 1]:.1f}±{rec['std']['fy']} cx {K[0, 2]:.1f}±{rec['std']['cx']} cy {K[1, 2]:.1f}±{rec['std']['cy']}；"
          f"k1 {D.ravel()[0]:.3f} k2 {D.ravel()[1]:.3f}；覆蓋 4×4 格 {len(cells)}/16 → {out}")


if __name__ == "__main__":
    main()
