#!/usr/bin/env python3
"""real_safe_home.py — 從任意姿勢安全回 HOME（使用者 2026-12-10「你可不可以寫一個安全回home的程式」；標定 f1210b 撞到旁邊物體後）。★ 新檔。
⚠ 含實驗室 IP（經 real_jog_urscript_v2）：只在本機 commit，不 push。
HOME＝[--pan, −90, 90, −90, −90, 0]（預設 pan 305＝R5 psi 125 的 HOME）。wrist_3 一律回 0（原本線材方向），不取等價圈。
候選走法（URScript movej＝關節空間同步內插，路徑＝關節值線性內插，故可用 FK 事先算）：
  A 直接：一次 movej 到 HOME。
  B 先收再轉：(1) 底座不動、其餘 5 軸到 HOME 值 (2) 只轉底座。
  C 先抬再收再轉：(0) 只把 shoulder_lift 轉到 −90（上臂朝上），其餘不動 (1)(2) 同 B。
依序檢查 A→B→C，取第一個全部通過的；都不過 → raise，不動。
檢查（每段內插 200 點，UR5e 標準 DH FK）：手肘、腕1/2/3、法蘭、相機（X＝SPEC_R4 §11）、夾爪指尖（法蘭 z 0.25 m，2F-140 近似、偏長）
  (i) 最低點高於桌面 MIN_Z（0.10 m；桌面＝DH z 0，實測桌面 −0.3 cm，偏保守）；起點本身已低於 MIN_Z 時，門檻改為「不低於起點最低點 −5 mm」（只准往上離開）；(ii) 各關節 |q| ≤ 360°。
  ⚠ 沒有周圍物體模型、沒有自碰撞模型：只保證不往下碰桌面。程式會印出底座掃過的方位範圍與最大伸出距離，周圍淨空要人確認。
執行：每段用 real_r5_capture_v2.run_segment（偏離規劃 > 3° stopj、5 s 不動 stopj、逾時 stopj），速度 a=v=0.2；整個流程只在開始前等一次 Enter。
用法（3090）：python3 real_safe_home.py            （--dry 只算不動）
"""
import argparse, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import real_r5_capture_v2 as R  # noqa: E402
U = R.U
MIN_Z, TIP = 0.10, 0.25
X = np.eye(4); X[:3, :3] = R.rpy_mat(R.X_RPY); X[:3, 3] = R.X_T


def key_points(q):
    T = np.eye(4); out = {}
    names = [None, "手肘", "腕1", "腕2", "腕3", "法蘭"]
    for i in range(6):
        ct, st, ca, sa = math.cos(q[i]), math.sin(q[i]), math.cos(R.DH_AL[i]), math.sin(R.DH_AL[i])
        T = T @ np.array([[ct, -st * ca, st * sa, R.DH_A[i] * ct], [st, ct * ca, -ct * sa, R.DH_A[i] * st], [0, sa, ca, R.DH_D[i]], [0, 0, 0, 1]])
        if names[i]:
            out[names[i]] = T[:3, 3].copy()
    out["相機"] = (T @ X)[:3, 3]; out["指尖"] = (T @ np.array([0, 0, TIP, 1]))[:3]
    return out


def check(segs):
    z0 = min(float(p[2]) for p in key_points(segs[0][0]).values()); thr = min(MIN_Z, z0 - 0.005)
    lowest = (9.0, None, None); reach = 0.0; az = []
    for si, (a, b) in enumerate(segs):
        if np.abs(np.degrees(b)).max() > 360:
            return False, f"段 {si + 1} 目標超出 ±360°", None
        for t in np.linspace(0, 1, 201):
            P = key_points(a + (b - a) * t)
            for k, p in P.items():
                if p[2] < lowest[0]:
                    lowest = (float(p[2]), k, si + 1)
                r = float(np.hypot(p[0], p[1])); reach = max(reach, r)
                if r > 0.15:
                    az.append(math.degrees(math.atan2(p[1], p[0])) % 360)
    info = dict(lowest_m=round(lowest[0], 3), lowest_part=lowest[1], lowest_seg=lowest[2], max_reach_m=round(reach, 2))
    info["threshold_m"] = round(thr, 3)
    if lowest[0] < thr:
        return False, f"最低 {lowest[1]} 高 {lowest[0]:.3f} m < 門檻 {thr:.3f}（段 {lowest[2]}）", info
    return True, "", info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pan", type=float, default=305.0); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--q-now", type=float, nargs=6, default=None, help="（離線測試用）指定目前關節，度"); a = ap.parse_args()
    q0 = np.radians(a.q_now) if a.q_now else np.array(U.read_q()[0])
    home = np.radians([a.pan, -90, 90, -90, -90, 0])
    print(f"目前 {np.round(np.degrees(q0), 2).tolist()} → HOME {np.round(np.degrees(home), 2).tolist()}", flush=True)
    mid_b = home.copy(); mid_b[0] = q0[0]
    lift = q0.copy(); lift[1] = home[1]
    cands = [("A 直接", [q0, home]), ("B 先收再轉", [q0, mid_b, home]), ("C 先抬再收再轉", [q0, lift, mid_b, home])]
    pick = None
    for name, wp in cands:
        segs = [(np.array(x), np.array(y)) for x, y in zip(wp[:-1], wp[1:])]
        ok, why, info = check(segs)
        print(f"  {name}：{'通過' if ok else '不過：' + why}  {info}", flush=True)
        if ok and pick is None:
            pick = (name, wp, info)
    if pick is None:
        raise RuntimeError("三種走法都不安全，不動；請用教導器手動移開後再跑")
    name, wp, info = pick
    d = np.degrees(home - q0)
    print(f"→ 採 {name}：底座轉 {d[0]:+.1f}°、手腕3 轉 {d[5]:+.1f}°；最低點 {info['lowest_part']} {info['lowest_m']} m；最大伸出 {info['max_reach_m']} m", flush=True)
    if abs(d[5]) > 180:
        print("  ⚠ 手腕3 轉超過半圈：注意相機線，有拉扯就按急停", flush=True)
    for i, p in enumerate(wp[1:], 1):
        print(f"  段 {i} → {np.round(np.degrees(p), 2).tolist()}", flush=True)
    if a.dry or a.q_now:
        print("（只算不動）"); return
    input("周圍淨空（底座轉過的方向、伸出範圍內）、手放急停，按 Enter 開始…\n")
    R.A = R.V = 0.2
    try:
        for i, p in enumerate(wp[1:], 1):
            cur = np.array(U.read_q()[0])
            r = R.run_segment(np.vstack([cur, p]), f"回HOME 段{i}")
            print(f"  段 {i} 到位 {r['t_exec']} s、終點差 {r['end_err_deg']}°", flush=True)
        print("→ 已到 HOME", flush=True)
    except (Exception, KeyboardInterrupt) as ex:
        U.send_script("stopj(2.0)\n"); print(f"[FAIL] {type(ex).__name__}: {ex}（已送 stopj）", flush=True); sys.exit(1)


if __name__ == "__main__":
    main()
