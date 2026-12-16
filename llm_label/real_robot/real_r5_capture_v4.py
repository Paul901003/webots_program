#!/usr/bin/env python3
"""real_r5_capture_v4.py — v4（12-14）：v3 每張照片的 intrinsics 欄寫死出廠內參檔（f1214b 起改用照片解的內參 intr_f1210h_f1214b）。
  改：內參 K、dist、來源檔一律讀 plan metadata（real_plan_paths_r5_f1214b 產）；metadata 沒有內參就 raise。其餘不變。v3 不動。
原說明：real_r5_capture_v3.py — v3（12-10）：配 real_plan_paths_r5_f1210h（板子中心＝場景中心）。X、桌面 z、ψ 一律讀 plan metadata（不再寫死、無 --psi）；
  world＝場景中心 (0.35,0,0)、桌面 z 0（Twb z＝−table_z）；底座整圈 k：只從「整份路徑都落在 ±360°」的 k 中選離目前最近者，目前不在該圈的 HOME 就 raise
  （請先 real_safe_home_v4.py 到該 HOME）。v2 不動。
原說明：real_r5_capture_v2.py — v2（12-10）：r5a 的 home→2 段手臂完全沒動 147 s（偏離 0、未逾時，使用者 Ctrl-C）；該段相鄰 waypoint 法蘭位移最小 0.07 mm、首步 1.57 mm < blend 3 mm
  （待驗證假設：控制器因 blend 半徑大於點距拒絕執行；教導器訊息未取得）。改：(1) blend 一律 0（每點停，同已驗證可動的單一 movej 送法）；
  (2) 送出後 NOMOVE_S 秒內六軸變化都 < 0.05° 且未到位 → 立刻 stopj 並報「控制器未執行」；(3) 段失敗時軌跡也寫進 run.json。v1 不動。
原說明：real_r5_capture.py — R5-4：實機照 MoveIt 規劃好的路徑走 12 視角、每視角拍一張（空桌面）（使用者 2026-12-10「可以實機跑看看」）。★ 新檔。
⚠ 含實驗室 IP（經 real_jog_urscript_v2）：只在本機 commit，不 push。
輸入：--plan（real_plan_paths_r5.py 產，本機 MoveIt＋實機相機 URDF＋工作空間球，13 段、waypoint 全複核有效）。
方向 --psi：路徑在 psi 135° 規劃；整組視角＋工作空間球隨底座方位剛體旋轉（碰撞模型只有桌面無限平面＋球，旋轉不變），
  故改 psi 只需所有 pan 加 (psi−135)°（12-10 實測：psi 135、k＝1 時 pan 最大 363.9° 超出 ±360° → 用 125）。
底座等價圈：MoveIt 的 pan 在 −180～180 附近；實機目前底座約 315°。取整數 k 使 HOME pan＋360k 最接近目前 pan，整份路徑 pan 一律加 360k
  （只平移整圈，形狀不變）；加完任何關節超出 ±360° 就 raise。
開始條件：目前六軸與（平移後）HOME 差都 ≤ START_TOL_DEG，否則 raise（請先回 HOME）。
執行：每段送一個 URScript 程式：依序 movej 經過該段所有 waypoint（a=v=0.3 rad/s(²)；中間點 blend r＝BLEND_M、最後一點 r＝0）。
  只有第一個動作（移到精確 HOME）前等 Enter，之後全部自動。
監控（fail loud）：每 0.1 s 讀 30003 關節；與規劃折線（逐段線性內插）的最近距離（六軸最大差）> DEV_STOP_DEG → 立刻 stopj 並停；
  逾時 TIMEOUT_S → stopj 並停；到位＝六軸與段終點差 < 0.1° 連續 5 次。
拍照（到達每個視角）：等 0.5 s、丟 10 張取新影像；拍照前後關節差 > 0.01° raise；/dev/video4 1280×720（同 R4）。
  每張記：實際關節、相機在 world 的位姿＝Twb·FK(q)·X（X＝SPEC_R4 §11 出廠內參版手眼；world＝場景中心在底座方位 psi、距離 d、桌面 z 0）、
  依相機位置算的視角名稱（同 e2e_capture.el_az_name，TARGET＝world (0.35,0,0)），與規劃名稱不同就記 name_mismatch（不中止，R5-5 檢查 i）。
輸出：runs/r5/<session>/<view_name>.png、<view_name>.json、run.json（逐段軌跡、偏差、時間）；session 目錄已存在就 raise。
用法（3090）：python3 real_r5_capture_v2.py --session r5b --plan runs/r5/planned_paths_real_f1210h.json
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
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_jog_urscript_v2 as U  # noqa: E402

DEV, W, H = "/dev/video4", 1280, 720
A = V = 0.3
BLEND_M = 0.0
NOMOVE_S = 5.0
DEV_STOP_DEG = 3.0
TIMEOUT_S = 300.0
START_TOL_DEG = 2.0
X_T = [-0.032305, -0.060980, 0.061214]; X_RPY = [-0.002133, 0.007007, -0.004763]
TARGET = np.array([0.35, 0.0, 0.0]); PLAN_PSI = 135.0
DH_D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]; DH_A = [0, -0.425, -0.3922, 0, 0, 0]; DH_AL = [math.pi / 2, 0, 0, math.pi / 2, -math.pi / 2, 0]


def fk(q):
    T = np.eye(4)
    for i in range(6):
        ct, st, ca, sa = math.cos(q[i]), math.sin(q[i]), math.cos(DH_AL[i]), math.sin(DH_AL[i])
        T = T @ np.array([[ct, -st * ca, st * sa, DH_A[i] * ct], [st, ct * ca, -ct * sa, DH_A[i] * st], [0, sa, ca, DH_D[i]], [0, 0, 0, 1]])
    return T


def rpy_mat(r):
    cr, sr, cp, sp, cy, sy = math.cos(r[0]), math.sin(r[0]), math.cos(r[1]), math.sin(r[1]), math.cos(r[2]), math.sin(r[2])
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def el_az_name(origin, target):
    d = np.asarray(origin, float) - np.asarray(target, float); dist = float(np.linalg.norm(d))
    el = round(math.degrees(math.asin(max(-1.0, min(1.0, d[2] / max(dist, 1e-9))))))
    if el >= 88:
        return "view_el90"
    return f"view_el{el:02d}_az{round(math.degrees(math.atan2(d[1], d[0])) % 360):03d}"


FAILED_TRAJ = []


def seg_dev(q, pts):
    """q 與折線 pts（N×6，弧度）的最近距離（六軸最大差，度）。"""
    best = 1e9
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a; L = float(ab @ ab)
        t = 0.0 if L < 1e-12 else min(1.0, max(0.0, float((q - a) @ ab) / L))
        best = min(best, float(np.degrees(np.abs(q - (a + t * ab))).max()))
    return best


def run_segment(pts, tag):
    lines = []
    for i, p in enumerate(pts[1:], 1):
        r = 0.0 if i == len(pts) - 1 else BLEND_M
        lines.append(f"  movej([{', '.join(f'{x:.6f}' for x in p)}], a={A}, v={V}, r={r})")
    txt = f"def r5seg():\n" + "\n".join(lines) + "\nend\n"
    t0 = time.time(); q_start = np.array(U.read_q()[0]); U.send_script(txt); traj = []; stable = 0; maxdev = 0.0
    FAILED_TRAJ.clear(); FAILED_TRAJ.extend([tag]); FAILED_TRAJ.append(traj)
    while True:
        q = np.array(U.read_q()[0]); t = time.time() - t0
        dev = seg_dev(q, pts); maxdev = max(maxdev, dev); err = float(np.degrees(np.abs(q - pts[-1])).max())
        traj.append([round(t, 3), round(dev, 3)] + [round(float(x), 6) for x in q])
        if dev > DEV_STOP_DEG:
            U.send_script("stopj(2.0)\n")
            raise RuntimeError(f"{tag}：偏離規劃路徑 {dev:.2f}° > {DEV_STOP_DEG}°，已 stopj")
        stable = stable + 1 if err < 0.1 else 0
        if t > NOMOVE_S and err >= 0.1 and float(np.degrees(np.abs(q - q_start)).max()) < 0.05:
            U.send_script("stopj(2.0)\n")
            raise RuntimeError(f"{tag}：送出 {NOMOVE_S} s 後手臂沒動（控制器未執行程式？看教導器訊息），已 stopj")
        if stable >= 5:
            return dict(tag=tag, t_exec=round(t, 2), end_err_deg=round(err, 4), max_dev_deg=round(maxdev, 3), n_wp=len(pts), traj=traj)
        if t > TIMEOUT_S:
            U.send_script("stopj(2.0)\n")
            raise RuntimeError(f"{tag}：逾時 {TIMEOUT_S} s（終點差 {err:.2f}°），已 stopj")
        time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--session", required=True); ap.add_argument("--plan", required=True); a = ap.parse_args()
    od = HERE / "runs" / "r5" / a.session
    if od.exists():
        raise FileExistsError(od)
    P = json.loads(Path(a.plan).read_text()); M = P["metadata"]; d = M["d_m"]
    X_T, X_RPY = M["X_t"], M["X_rpy"]; TZ = M["table_z"]
    if not all(k in M for k in ("K", "dist", "intr_path")):
        raise RuntimeError("plan metadata 沒有內參（K/dist/intr_path）：請用 real_plan_paths_r5_f1214b.py 以後的 plan")
    X = np.eye(4); X[:3, :3] = rpy_mat(X_RPY); X[:3, 3] = X_T
    psi = math.radians(M["psi_deg"]); Twb = np.eye(4); c, s = math.cos(-psi), math.sin(-psi); Twb[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; Twb[:3, 3] = [0.35 - d, 0, -TZ]
    q0 = np.array(U.read_q()[0]); home = np.radians(M["home_deg"])
    allp = np.vstack([np.array([w["positions"] for w in sg["waypoints"]]) for sg in P["paths"]])
    ks = [k_ for k_ in range(-2, 3) if np.abs(allp[:, 0] + 2 * math.pi * k_).max() <= 2 * math.pi and np.abs(allp).max() <= 2 * math.pi + 1e-9]
    if not ks:
        raise RuntimeError("沒有任何整圈 k 讓整份路徑落在 ±360°")
    k = min(ks, key=lambda k_: abs(q0[0] - home[0] - 2 * math.pi * k_)); shift = np.array([2 * math.pi * k, 0, 0, 0, 0, 0])
    segs = []
    for sg in P["paths"]:
        pts = np.array([w["positions"] for w in sg["waypoints"]]) + shift
        if np.abs(pts).max() > 2 * math.pi:
            raise RuntimeError(f"{sg['from_id']}→{sg['to_id']} 平移後超出 ±360°")
        segs.append((sg, pts))
    home_s = home + np.array([2 * math.pi * k, 0, 0, 0, 0, 0])
    e0 = float(np.degrees(np.abs(q0 - home_s)).max())
    print(f"目前關節 {np.round(np.degrees(q0), 2).tolist()}；HOME（底座加 {360 * k}°）{np.round(np.degrees(home_s), 2).tolist()}；最大差 {e0:.2f}°", flush=True)
    if e0 > START_TOL_DEG:
        raise RuntimeError(f"目前姿勢離 HOME {e0:.2f}° > {START_TOL_DEG}°：請先回 HOME")
    names = {v["id"]: v["name"] for v in P["views"]}
    od.mkdir(parents=True)
    cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2); cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (W, H):
        raise RuntimeError("解析度設定失敗")
    for _ in range(30):
        cap.read()
    log = dict(ok=False, segments=[], shots=[]); t_all = time.time()
    try:
        print("== 第一個動作：移到精確 HOME（小幅）", flush=True)
        input("確認急停在手邊、桌面淨空、教導器速度維持低速，按 Enter 開始；之後 13 段全部自動執行（Ctrl-C 取消）…\n")
        r = run_segment(np.vstack([q0, home_s]), "→HOME"); log["segments"].append(r)
        for sg, pts in segs:
            pts = np.vstack([np.array(U.read_q()[0]), pts[1:]])
            tag = f"{sg['from_id']}→{sg['to_id']}"
            print(f"== {tag}（{len(pts)} 點）", flush=True)
            r = run_segment(pts, tag); log["segments"].append(r)
            print(f"   到位 {r['t_exec']} s、偏離規劃最大 {r['max_dev_deg']}°", flush=True)
            if sg["to_id"] == "home":
                continue
            time.sleep(0.5); q1 = np.array(U.read_q()[0])
            for _ in range(10):
                cap.read()
            ok, img = cap.read(); q2 = np.array(U.read_q()[0])
            if not ok or img.shape[:2] != (H, W):
                raise RuntimeError("讀不到影像")
            dq = float(np.degrees(np.abs(q1 - q2)).max())
            if dq > 0.01:
                raise RuntimeError(f"拍照期間關節變了 {dq:.4f}°")
            Tc = Twb @ fk(q1) @ X; nm = el_az_name(Tc[:3, 3], TARGET); plan_nm = names[sg["to_id"]]
            cv2.imwrite(str(od / f"{plan_nm}.png"), img)
            rec = dict(view=plan_nm, name_from_fk=nm, name_mismatch=nm != plan_nm, q_rad=q1.tolist(), q_deg=np.round(np.degrees(q1), 4).tolist(),
                       T_world_cam=Tc.tolist(), cam_dist_to_target_m=round(float(np.linalg.norm(Tc[:3, 3] - TARGET)), 4), dq_during_deg=round(dq, 5),
                       image=f"{plan_nm}.png", image_wh=[W, H],
                       build_meta=dict(script="llm_label/real_robot/real_r5_capture_v4.py", plan=a.plan, built=datetime.datetime.now().isoformat(timespec="seconds"),
                                       host=socket.gethostname(), dev=DEV, X_t=X_T, X_rpy=X_RPY, d_m=d, psi_deg=M["psi_deg"], table_z=TZ, pan_shift_deg=360 * k,
                                       intrinsics=M["intr_path"], K=M["K"], dist=M["dist"]))
            (od / f"{plan_nm}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False)); log["shots"].append(dict(view=plan_nm, fk_name=nm))
            print(f"   拍照 {plan_nm}（FK 名稱 {nm}{'，★不符' if nm != plan_nm else ''}）", flush=True)
        log["ok"] = True
    except (Exception, KeyboardInterrupt) as ex:
        U.send_script("stopj(2.0)\n")
        log["error"] = f"{type(ex).__name__}: {ex}"; log["failed_segment"] = FAILED_TRAJ[:1]; log["failed_traj"] = FAILED_TRAJ[1] if len(FAILED_TRAJ) > 1 else None
        print(f"[FAIL] {log['error']}（已送 stopj）", flush=True)
    finally:
        cap.release()
        log.update(t_total_s=round(time.time() - t_all, 1), build_meta=dict(script="llm_label/real_robot/real_r5_capture_v4.py", plan=a.plan, A=A, V=V, blend_m=BLEND_M,
                   dev_stop_deg=DEV_STOP_DEG, timeout_s=TIMEOUT_S, pan_shift_deg=360 * k, psi_deg=M["psi_deg"], built=datetime.datetime.now().isoformat(timespec="seconds"), argv=sys.argv))
        (od / "run.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
        print(f"→ {od}（ok={log['ok']}，拍 {len(log['shots'])}/12，名稱不符 {sum(1 for x in log['shots'] if x['view'] != x['fk_name'])}，總時間 {log['t_total_s']} s）", flush=True)
    sys.exit(0 if log["ok"] else 1)


if __name__ == "__main__":
    main()
