#!/usr/bin/env python3
"""real_r8_exec.py — R8 實機執行（SPEC_R8_task_menu_viz.md §3.7）。★ 新檔（2026-12-15）。＝real_r7_exec.py，差別：最後提問改用指令原文（5 類任務 A 不一定是名稱）、輸出 runs/r8exec/<session>/、不再解析 Put the A on the B。
原說明（r7）：real_r7_exec.py — R7 第 6 段：規劃軌跡實機執行（SPEC_R7_one_command.md §16）。
＝real_r6c_exec.py，差別：
  1 --auto（預設）：各段前只印內容不等 Enter（run_r7.sh 第 5 段已等一次 Enter）；--step：恢復每段等 Enter（＝r6c）。失敗後的「開爪？」「倒退？」詢問兩種模式都保留、倒退每段仍等 Enter。
  2 最後詢問改用指令的 A、B（real_r7_task_inputs.parse），不再寫死綠／白方塊。
  3 輸出 runs/r7exec/<session>/run.json；script／spec 換成本檔。IP 由環境變數 UR_IP（經 real_r5_capture_v6／U）。
用法（3090 主機）：UR_IP=<ip> python3 real_r7_exec.py --plan <規劃紀錄 json> --meta <r6_input_meta.json> --session <名> [--scale 2] [--step]
原說明（real_r6c_exec.py）：
real_r6c_exec.py — R6c：r6b 規劃的夾放軌跡在實機執行（SPEC_R6c_real_exec.md；使用者 12-14「是是」）。★ 新檔。⚠ 含實驗室 IP（經 v6／U／夾爪）：只在本機 commit，不 push。
手臂送法 import real_r5_capture_v6（run_segment＝movej＋監控、run_segment_servo＝servoj 控制器內插＋監控；不複製、不改）；夾爪 gripper_socket2。
步驟（每段前印出內容、等 Enter；Ctrl-C 取消）：
  0 現場讀姿勢，與拍照 HOME（＋360k）差 ≤ START_TOL_DEG　1 夾爪全開（OBJ 3、POS ≤ 5）　2 拍照 HOME → 模擬 HOME（movej）
  3..：最後一輪 trajectory 逐段：rrt／cartesian → servoj（時間 ×--scale）；gripper 合＝POS 255（SPE 0、FOR 50），須 OBJ 2，否則開爪停；開＝POS 0（OBJ 3）。
  pick 抬起後、place 下降前讀 OBJ 須仍為 2。結束停在原地，問使用者綠方塊是否在白方塊上（寫進 run.json）。
失敗：stopj（監控已送）→ 印姿勢與夾爪 → 問要不要開爪 → 問要不要把已執行的手臂段倒著走回（每段等 Enter）。
用法（3090）：python3 real_r6c_exec.py --plan <規劃紀錄 json> --meta <r6_input_meta.json> --session <名> [--scale 2]"""
import argparse
import datetime
import json
import math
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "experiments" / "e2e_single_session_20261209" / "real"))
import real_r5_capture_v6 as V6   # noqa: E402
from gripper_socket2 import Gripper  # noqa: E402

U = V6.U
CAPTURE_HOME = [-44.57, -98.0, 90.0, -82.0, -90.0, 0.0]   # planned_paths_real_f1214b.json metadata.home_deg
SIM_HOME = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
START_TOL_DEG = 2.0
SEG_START_TOL_DEG = 0.5
G_SPE, G_FOR = 0, 50
TIP = 0.2357


STEP = False   # --step 時改 True


def ask(msg):
    if STEP:
        input(f"\n>>> {msg}\n    按 Enter 送出（Ctrl-C 取消）…")
    else:
        print(f"\n>>> {msg}（--auto：不等待）", flush=True)


def tip_z(Twb2, qdeg):
    T = Twb2 @ V6.fk(np.radians(qdeg)); return round(float(T[2, 3] + T[2, 2] * TIP), 4)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--plan", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--session", required=True); ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--step", action="store_true")
    a = ap.parse_args()
    global STEP
    STEP = a.step
    if a.scale < 1:
        raise RuntimeError("--scale 不可 < 1")
    od = HERE / "runs" / "r8exec" / a.session
    if od.exists():
        raise FileExistsError(od)
    R = json.loads(Path(a.plan).read_text())["task"]; last = R["rounds"][-1]; co = last["check_o"]
    # R8 閘門（SPEC_R8 §2、§3.7）：goal 有解（goal_pred 非 None）→ 要「可行且正確」（同 r7）；描述型 goal 無解（stage=planned_goal_unresolved，
    # 照正式規則第一個可執行計畫即停，「正確」無法判定）→ 只要求可行，對錯由使用者最後判定。
    # 2026-12-16 修（3090 乾跑 r8_20261216_000906）：goal 無解時規劃程式填佔位目標 (B,B)（plan_formal_pp_bbox.py:231），check_o.feasible 恆 False
    # （goal_not_reached）；規劃程式自己對無解的規則是「本輪動作都成功」且保留軌跡（同檔 :257、:260），閘門照它，不看 feasible。
    need_correct = R.get("goal_pred") is not None
    if not (R["executable"] and last["executable"] and co.get("trajectory") and ((R["correct"] and co["feasible"]) if need_correct else True)):
        raise RuntimeError(f"規劃最後一輪不符執行條件（goal_pred={R.get('goal_pred')}、可執行={R['executable']}、正確={R['correct']}）")
    Twb2 = np.array(json.loads(Path(a.meta).read_text())["Twb2"], float)
    traj = co["trajectory"]
    if traj[0]["segments"][0]["points"][0] != SIM_HOME:
        raise RuntimeError(f"軌跡起點不是模擬 HOME：{traj[0]['segments'][0]['points'][0]}")
    allp = np.radians(np.vstack([np.array(g["points"]) for s in traj for g in s["segments"] if g["kind"] != "gripper"] + [np.array([SIM_HOME])]))
    q0 = np.array(U.read_q()[0]); t_read = datetime.datetime.now().isoformat(timespec="seconds")
    ks = [k for k in range(-2, 3) if np.abs(allp[:, 0] + 2 * math.pi * k).max() <= 2 * math.pi and np.abs(allp).max() <= 2 * math.pi + 1e-9]
    if not ks:
        raise RuntimeError("沒有整圈 k 讓整份路徑落在 ±360°")
    cap_home = np.radians(CAPTURE_HOME)
    k = min(ks, key=lambda k_: abs(q0[0] - cap_home[0] - 2 * math.pi * k_)); shift = np.array([2 * math.pi * k, 0, 0, 0, 0, 0])
    cap_s, sim_s = cap_home + shift, np.radians(SIM_HOME) + shift
    e0 = float(np.degrees(np.abs(q0 - cap_s)).max())
    print(f"[0] 現場姿勢（{t_read}）{np.round(np.degrees(q0), 2).tolist()}；拍照 HOME（底座＋{360 * k}°）{np.round(np.degrees(cap_s), 2).tolist()}；最大差 {e0:.2f}°", flush=True)
    if e0 > START_TOL_DEG:
        raise RuntimeError(f"目前姿勢離拍照 HOME {e0:.2f}° > {START_TOL_DEG}°：請先回拍照 HOME（real_safe_home_v4.py）")
    od.mkdir(parents=True)
    log = dict(script="llm_label/real_robot/real_r8_exec.py", spec="SPEC_R8_task_menu_viz.md §3.7", task_type=R.get("type"), stage=R.get("stage"), mode="step" if a.step else "auto", plan=str(Path(a.plan).resolve()), meta=str(Path(a.meta).resolve()),
               instruction=R["instruction"], final_plan=R["final_plan"], scale=a.scale, pan_shift_deg=360 * k, q_start_deg=np.degrees(q0).round(4).tolist(),
               host=socket.gethostname(), started=datetime.datetime.now().isoformat(timespec="seconds"), steps=[], ok=False)
    done_arm = []   # 已執行的手臂段（pts, times）供倒退
    g = Gripper(U.UR_IP)

    def save():
        (od / "run.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))

    def grip(pos, need_obj, tag):
        obj, p, sec = g.move(pos, G_SPE, G_FOR)
        r = dict(tag=tag, cmd_pos=pos, obj=obj, pos=p, sec=sec); log["steps"].append(r); save()
        print(f"    夾爪 {tag}：OBJ={obj} POS={p} {sec} s", flush=True)
        if obj != need_obj:
            raise RuntimeError(f"{tag}：OBJ={obj}（需要 {need_obj}）")
        return r

    def check_obj(tag):
        o = g.get("OBJ"); log["steps"].append(dict(tag=tag, obj=o)); save()
        print(f"    檢查夾持 {tag}：OBJ={o}", flush=True)
        if o != 2:
            raise RuntimeError(f"{tag}：OBJ={o}，物體不在夾爪中")

    try:
        st = g.state()
        if st["STA"] != 3:
            raise RuntimeError(f"夾爪未啟動 {st}")
        ask("[1] 夾爪全開（POS 0）")
        r = grip(0, 3, "open_start")
        if r["pos"] > 5:
            raise RuntimeError("夾爪沒有全開")
        ask(f"[2] 拍照 HOME → 模擬 HOME（movej；底座 +44.57°、肩 +8°、腕1 −8°）目標 {np.round(np.degrees(sim_s), 2).tolist()}")
        r = V6.run_segment(np.vstack([np.array(U.read_q()[0]), sim_s]), "capture_home→sim_home"); log["steps"].append(r); save()
        print(f"    到位 {r['t_exec']} s、偏離最大 {r['max_dev_deg']}°", flush=True)
        n = 3
        for s in traj:
            act = s["action"]
            for gi, gs in enumerate(s["segments"]):
                tag = f"{act}#{gi}:{gs['kind']}"
                if gs["kind"] == "gripper":
                    if gs["finger_to"] > gs["finger_from"]:
                        ask(f"[{n}] {tag}：合爪（POS 255、SPE {G_SPE}、FOR {G_FOR}），需 OBJ 2")
                        try:
                            grip(255, 2, tag)
                        except RuntimeError:
                            print("    沒夾到 → 開爪", flush=True); g.move(0, G_SPE, G_FOR); raise
                    else:
                        check_obj(f"{tag}（開爪前）")
                        ask(f"[{n}] {tag}：開爪（POS 0）")
                        grip(0, 3, tag)
                else:
                    pts = np.radians(np.array(gs["points"])) + shift; tms = np.array(gs["times"], float)
                    qn = np.array(U.read_q()[0]); d0 = float(np.degrees(np.abs(qn - pts[0])).max())
                    if d0 > SEG_START_TOL_DEG:
                        raise RuntimeError(f"{tag}：起點與目前姿勢差 {d0:.2f}° > {SEG_START_TOL_DEG}°")
                    pts[0] = qn
                    desc = f"終點關節 {np.round(np.degrees(pts[-1]), 2).tolist()}、指尖 z {tip_z(Twb2, np.degrees(pts[-1] - shift))} m、規劃×{a.scale}＝{tms[-1] * a.scale:.1f} s、{len(pts)} 點"
                    ask(f"[{n}] {tag}：{desc}")
                    r = V6.run_segment_servo(pts, tms, tag, a.scale); log["steps"].append({k_: v for k_, v in r.items()}); save()
                    done_arm.append((pts, tms, tag))
                    print(f"    到位 {r['t_exec']} s、偏離最大 {r['max_dev_deg']}°", flush=True)
                    if act.startswith("pick") and gi == len(s["segments"]) - 1:
                        check_obj(f"{tag}（抬起後）")
                    if act.startswith("place") and gs["kind"] == "rrt":
                        check_obj(f"{tag}（下降前）")
                n += 1
        ans = input(f"\n>>> 任務「{R['instruction']}」有沒有完成？輸入 y / n / 其他描述：").strip()
        log.update(ok=True, user_judgement=ans, finished=datetime.datetime.now().isoformat(timespec="seconds")); save()
        print(f"→ {od / 'run.json'}（結束：停在原地；回 HOME 請用 real_safe_home_v4.py）", flush=True)
    except BaseException as e:
        log.update(error=repr(e), failed_at=datetime.datetime.now().isoformat(timespec="seconds"), failed_traj=V6.FAILED_TRAJ[:2]); save()
        try:
            U.send_script("stopj(2.0)\n")
        except Exception:
            pass
        q = np.array(U.read_q()[0])
        print(f"\n!!! 失敗：{e!r}\n    目前姿勢 {np.round(np.degrees(q), 2).tolist()}；夾爪 {g.state()}", flush=True)
        try:
            if input(">>> 要開爪嗎？（夾著東西請先扶住）輸入 y 才開：").strip() == "y":
                print(g.move(0, G_SPE, G_FOR), flush=True)
            if done_arm and input(f">>> 要把已執行的 {len(done_arm)} 個手臂段倒著走回嗎？輸入 y 才走（每段仍等 Enter）：").strip() == "y":
                for pts, tms, tag in reversed(done_arm):
                    qn = np.array(U.read_q()[0]); rp = pts[::-1].copy(); rt = tms[-1] - tms[::-1]
                    if float(np.degrees(np.abs(qn - rp[0])).max()) > SEG_START_TOL_DEG:
                        print(f"    {tag} 倒退起點與目前姿勢差太大，停止倒退", flush=True); break
                    rp[0] = qn; ask(f"倒退 {tag}")
                    r = V6.run_segment_servo(rp, rt, "reverse:" + tag, a.scale); log.setdefault("reverse", []).append(r); save()
        finally:
            save()
        raise
    finally:
        g.close_sock()


if __name__ == "__main__":
    main()
