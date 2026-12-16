#!/usr/bin/env python3
"""real_r5_return_home.py — 手臂停在某段規劃路徑中途時，沿「同一段路徑倒著走」回到 HOME（12-10 r5a 後手臂停在 home→2 的 waypoint 17）。★ 新檔。
⚠ 含實驗室 IP（經 real_jog_urscript_v2）：只在本機 commit，不 push。
- 讀目前關節；對 --plan 每段（pan 加 360k＋(psi−135)°，同 real_r5_capture_v2）算目前姿勢離折線的距離，取最小者；> ON_PATH_DEG 就 raise（不在任何規劃路徑上，不自動走）。
- 只接受該段起點是 home 的段（倒著走會回 HOME）；否則 raise。
- 路徑：目前姿勢 → 該段中「目前位置之前」的 waypoint 倒序 → 該段起點（HOME）。這些點都是 MoveIt 規劃且逐點複核過的。
- 執行用 real_r5_capture_v2.run_segment（blend 0、偏離 > 3° stopj、5 s 不動 stopj）。送出前等 Enter。
用法（3090）：python3 real_r5_return_home.py --plan runs/r5/planned_paths_real_r058.json --psi 125
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import real_r5_capture_v2 as R  # noqa: E402
U = R.U
ON_PATH_DEG = 0.5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--plan", required=True); ap.add_argument("--psi", type=float, required=True); a = ap.parse_args()
    P = json.loads(Path(a.plan).read_text()); home = np.radians(P["metadata"]["home_deg"])
    q0 = np.array(U.read_q()[0]); rot = math.radians(a.psi - R.PLAN_PSI)
    k = round((q0[0] - (home[0] + rot)) / (2 * math.pi)); shift = np.array([2 * math.pi * k + rot, 0, 0, 0, 0, 0])
    best = None
    for sg in P["paths"]:
        pts = np.array([w["positions"] for w in sg["waypoints"]]) + shift
        dv = R.seg_dev(q0, pts)
        if best is None or dv < best[0]:
            best = (dv, sg, pts)
    dv, sg, pts = best
    print(f"目前關節 {np.round(np.degrees(q0), 2).tolist()}；最近路段 {sg['from_id']}→{sg['to_id']}，偏離 {dv:.3f}°", flush=True)
    if dv > ON_PATH_DEG:
        raise RuntimeError(f"不在規劃路徑上（{dv:.2f}° > {ON_PATH_DEG}°），不自動走")
    if sg["from_id"] != "home":
        raise RuntimeError(f"最近路段起點是 {sg['from_id']} 不是 home，倒著走回不到 HOME")
    i = int(np.argmin([float(np.degrees(np.abs(q0 - p)).max()) for p in pts]))
    back = np.vstack([q0] + [pts[j] for j in range(i, -1, -1)])
    if float(np.degrees(np.abs(back[1] - q0)).max()) < 0.05:
        back = np.vstack([q0, back[2:]])
    print(f"沿 {sg['from_id']}→{sg['to_id']} 倒走：從 waypoint {i} 回到 0（{len(back)} 點），終點 {np.round(np.degrees(back[-1]), 2).tolist()}", flush=True)
    input("確認急停在手邊，按 Enter 送出（Ctrl-C 取消）…\n")
    try:
        r = R.run_segment(back, "回HOME")
        print(f"→ 到位 {r['t_exec']} s、終點差 {r['end_err_deg']}°、偏離最大 {r['max_dev_deg']}°", flush=True)
    except (Exception, KeyboardInterrupt) as ex:
        U.send_script("stopj(2.0)\n"); print(f"[FAIL] {type(ex).__name__}: {ex}（已送 stopj）", flush=True); sys.exit(1)


if __name__ == "__main__":
    main()
