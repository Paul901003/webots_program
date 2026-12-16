#!/usr/bin/env python3
"""real_look_down_v3.py — v3（12-14）：底座已退一圈，HOME 改為 [−44.39,−98,90,−82,−90,0]（SPEC_R5 §9）；v2 寫死 HOME 305° → 同構型檢查必失敗。
  改：HOME 由 --home 給（預設新 HOME）；同構型判準、IK 底座/手腕3 換圈都對這個 HOME。其餘邏輯不變。v2 不動。
  X（法蘭→相機）改讀 --current（預設 runs/calib/current.json＝f1210h 已接受）的 X_flange_cam，同時替換 real_safe_home 的 X（桌面檢查的相機點）；v2 用的是 capture_v2 內寫死的舊 X。
  注意：相機朝向參考＝HOME 時相機姿態，HOME 換了（底座 +10.61°、後仰 8°）→ 同一 --yaw 與 v2 結果不同；要重現 v2 的姿勢需另算 yaw。
原說明：real_look_down_v2.py — v2（12-10）：加 --yaw（相機繞鉛垂軸再轉幾度）。f1210d 起點相機高 0.40、板子長邊沿影像垂直方向，外框約 640 px＞畫面高 720 的餘裕，
  18 個標定姿勢全「角點出畫面」；以實測板子位姿合成影像離線重跑規劃：h0.40/yaw0 → 0 個（重現實機）、h0.40/yaw−70 → 14、h0.50/yaw0 → 12。v1 不動。
原說明：real_look_down.py — 把相機移到桌上某點正上方、朝下看（R5 標定起點用；使用者 2026-12-10 板子移到距底座約 0.715 m 後，HOME 看不到整塊板子；
  前次用 Freedrive 找起點，手臂落在 HOME 的鏡像構型〔手肘 −91°〕，標定姿勢沿用該構型、中途撞到旁邊物體）。★ 新檔。
⚠ 含實驗室 IP（經 real_jog_urscript_v2）：只在本機 commit，不 push。
- 目標點：DH base 水平距離 --d（預設 0.715）、方位 --psi（度）、相機離桌面 --h（預設 0.40 m，HOME 時約 0.43）。
- 相機朝向：HOME 時相機的姿態（實測 X）繞底座 z 軸轉 (psi − psi_HOME)；psi_HOME＝HOME 時光軸打到桌面點的方位（FK 算）。
- IK：ur_ik_analytic.ik8 全部 8 解，只留「與 HOME 同構型」（手肘 > 0、手腕2 < 0、底座與 HOME 差 < 90°；與 real_safe_home_v3 同判準），取與 HOME 關節差最小者；沒有就 raise。
- 起點必須是 HOME 構型（同判準），否則 raise（請先 real_safe_home_v3.py）。
- 安全檢查：real_safe_home.check（關節內插 200 點 FK；最低點 ≥ 0.10 m；|q| ≤ 360°）；只防往下碰桌面，周圍物體沒有模型。
- 執行：現場讀姿態 → 規劃 → 印出 → Enter → 再讀一次，與規劃時差 > 0.5° raise → run_segment（a=v=0.2，偏離 > 3°／5 s 不動 stopj）。
用法（3090）：python3 real_look_down_v3.py --psi 135.61 --d 0.6999 --yaw <見 SPEC> --dry
"""
import argparse, datetime, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import real_safe_home as V1  # noqa: E402
import real_safe_home_v3 as V3  # noqa: E402
import ur_ik_analytic as IK  # noqa: E402
R, U, X = V1.R, V1.U, V1.X
HOME_DEG = [-44.39, -98.0, 90.0, -82.0, -90.0, 0.0]   # SPEC_R5 §9 新 HOME（k＝0 圈）


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--psi", type=float, required=True); ap.add_argument("--d", type=float, default=0.715)
    ap.add_argument("--h", type=float, default=0.40); ap.add_argument("--yaw", type=float, default=0.0); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--home", type=float, nargs=6, default=HOME_DEG)
    ap.add_argument("--current", default=str(HERE / "runs" / "calib" / "current.json")); a = ap.parse_args()
    global X
    X = np.array(json.loads(Path(a.current).read_text())["X_flange_cam"], float); V1.X = X
    print(f"X 來源 {a.current}：t {np.round(X[:3, 3], 4).tolist()}", flush=True)
    home = np.radians(a.home)
    TcH = R.fk(home) @ X; o, z = TcH[:3, 3], TcH[:3, 2]; hit = o - o[2] / z[2] * z; psiH = math.degrees(math.atan2(hit[1], hit[0]))
    rot = math.radians(a.psi - psiH + a.yaw); Rz = np.array([[math.cos(rot), -math.sin(rot), 0], [math.sin(rot), math.cos(rot), 0], [0, 0, 1]])
    Tc = np.eye(4); Tc[:3, :3] = Rz @ TcH[:3, :3]; Tc[:3, 3] = [a.d * math.cos(math.radians(a.psi)), a.d * math.sin(math.radians(a.psi)), a.h]
    Tf = Tc @ np.linalg.inv(X)
    sols = []
    for s in IK.ik8(Tf):
        s = np.array(s); s[0] += 2 * math.pi * round((home[0] - s[0]) / (2 * math.pi)); s[5] += 2 * math.pi * round((home[5] - s[5]) / (2 * math.pi))
        if V3.same_branch(s, home) and np.abs(R.fk(s) @ X - Tc).max() < 1e-6:
            sols.append(s)
    if not sols:
        raise RuntimeError("沒有與 HOME 同構型的 IK 解")
    qt = min(sols, key=lambda s: float(np.abs(s - home).max()))
    q0 = np.array(U.read_q()[0]); print(f"現場讀取 {datetime.datetime.now().strftime('%H:%M:%S')}：{np.round(np.degrees(q0), 2).tolist()}", flush=True)
    if not V3.same_branch(q0, home):
        raise RuntimeError("目前不是 HOME 構型：先跑 real_safe_home_v4.py --home ...")
    ok, why, info = V1.check([(q0, qt)])
    print(f"目標：相機在 d {a.d} m、方位 {a.psi}°、離桌 {a.h} m 正上方朝下、yaw {a.yaw}°（HOME 時看方位 {psiH:.1f}°）", flush=True)
    print(f"  → 關節 {np.round(np.degrees(qt), 2).tolist()}（各軸轉 {np.round(np.degrees(qt - q0), 1).tolist()}）；檢查 {'通過' if ok else '不過：' + why} {info}", flush=True)
    if not ok:
        raise RuntimeError(why)
    if a.dry:
        print("（只算不動）"); return
    input("周圍淨空、手放急停，按 Enter…\n")
    q1 = np.array(U.read_q()[0])
    if float(np.degrees(np.abs(q1 - q0)).max()) > 0.5:
        raise RuntimeError("規劃後手臂動過：不動，請重跑")
    R.A = R.V = 0.2
    try:
        r = R.run_segment(np.vstack([q1, qt]), "俯視"); print(f"→ 到位 {r['t_exec']} s、終點差 {r['end_err_deg']}°", flush=True)
    except (Exception, KeyboardInterrupt) as ex:
        U.send_script("stopj(2.0)\n"); print(f"[FAIL] {type(ex).__name__}: {ex}（已送 stopj）", flush=True); sys.exit(1)


if __name__ == "__main__":
    main()
