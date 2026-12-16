#!/usr/bin/env python3
"""real_safe_home_v2.py — v2（12-10）：v1 沒判斷「手臂構型」。使用者手動調到 HOME 附近的實際姿勢 [144.86,−77.1,−91.19,−100.37,92.9,−345.2]
  外觀接近 HOME（法蘭朝下、距底座 0.41 m），但它是 HOME 法蘭位姿 8 組 IK 解中的另一組（≈[155.3,−90,−90,−90,90,30.3]：肩反、肘下、腕翻），
  v1 直接 movej 會讓底座轉 160°、手肘從 −91° 穿過伸直翻到 +90°、手腕3 轉 345°（使用者「動作是錯的」）。v1 不動。
改：先判斷構型是否與 HOME 相同（手肘正負號、手腕2 正負號、底座差 < 90°）。
  相同 → 同 v1（A 直接／B 先收再轉／C 先抬再收再轉，取第一個通過 FK 檢查者）。
  不同 → D 經「蠟燭姿勢」換構型：(1) 原底座角、原手腕3 → [pan, −90, 0, −90, 0, w3]（整支手臂直立，伸出最小）
         (2) 直立狀態下只轉底座到 HOME pan、手腕3 到 0 (3) 直立 → HOME（手肘 0→90、手腕2 0→−90）。三段都做 FK 檢查。
  ⚠ 直立時手臂頂端約離底座 1.2–1.3 m 高：上方要淨空。
檢查、執行、限制同 v1（real_safe_home.py：只防往下碰桌面；周圍物體、自碰撞沒有模型；偏離 > 3°／5 s 不動／逾時 → stopj；a=v=0.2）。
用法（3090）：python3 real_safe_home_v2.py --dry   （確認後去掉 --dry）
"""
import argparse, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import real_safe_home as V1  # noqa: E402
R, U = V1.R, V1.U


def same_branch(q, home):
    return (np.sign(q[2]) == np.sign(home[2])) and (np.sign(q[4]) == np.sign(home[4])) and abs(math.degrees(q[0] - home[0])) < 90


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pan", type=float, default=305.0); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--q-now", type=float, nargs=6, default=None); a = ap.parse_args()
    q0 = np.radians(a.q_now) if a.q_now else np.array(U.read_q()[0])
    home = np.radians([a.pan, -90, 90, -90, -90, 0])
    print(f"目前 {np.round(np.degrees(q0), 2).tolist()} → HOME {np.round(np.degrees(home), 2).tolist()}", flush=True)
    sb = same_branch(q0, home)
    print(f"構型：{'與 HOME 相同' if sb else '與 HOME 不同（手肘/手腕2 正負號或底座差 ≥ 90°）→ 經直立姿勢換構型'}", flush=True)
    if sb:
        mid_b = home.copy(); mid_b[0] = q0[0]; lift = q0.copy(); lift[1] = home[1]
        cands = [("A 直接", [q0, home]), ("B 先收再轉", [q0, mid_b, home]), ("C 先抬再收再轉", [q0, lift, mid_b, home])]
    else:
        c1 = np.radians([math.degrees(q0[0]), -90, 0, -90, 0, math.degrees(q0[5])])
        c2 = np.radians([a.pan, -90, 0, -90, 0, 0])
        cands = [("D 經直立換構型", [q0, c1, c2, home])]
    pick = None
    for name, wp in cands:
        ok, why, info = V1.check([(np.array(x), np.array(y)) for x, y in zip(wp[:-1], wp[1:])])
        print(f"  {name}：{'通過' if ok else '不過：' + why}  {info}", flush=True)
        if ok and pick is None:
            pick = (name, wp, info)
    if pick is None:
        raise RuntimeError("沒有安全走法，不動；請用教導器手動移開後再跑")
    name, wp, info = pick
    print(f"→ 採 {name}；最低點 {info['lowest_part']} {info['lowest_m']} m；最大伸出 {info['max_reach_m']} m", flush=True)
    prev = q0
    for i, p in enumerate(wp[1:], 1):
        d = np.degrees(p - prev); prev = p
        print(f"  段 {i} → {np.round(np.degrees(p), 2).tolist()}（各軸轉 {np.round(d, 1).tolist()}）", flush=True)
    if a.dry or a.q_now:
        print("（只算不動）"); return
    input("周圍與上方淨空、手放急停，按 Enter 開始…\n")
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
