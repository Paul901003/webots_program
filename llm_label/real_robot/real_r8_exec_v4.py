#!/usr/bin/env python3
"""real_r8_exec_v4.py — ＝real_r8_exec_v3.py，唯一差別（SPEC_R8c_home_return.md §7.10；★ 新檔 2026-12-16，v3 不動）：
失敗後回家前先比目前姿勢（扣底座整圈偏移）與拍照 HOME，六軸最大差 ≤ 0.5° → 印「已在拍照 HOME」、不規劃不送指令。
（v3 本機乾跑 r8_20261216_053013：手臂沒離開 HOME 就失敗 → 回家路徑只有 1 點 → seg_dev 需 ≥2 點、回傳初值 1e9 → 「偏離 1000000000°」stopj。）
原說明：real_r8_exec_v3.py — R8d 實機執行（SPEC_R8c_home_return.md §7.3）。★ 新檔（2026-12-16）。real_r8_exec_v2.py 不動。
＝real_r8_exec_v2.py，唯一差別：失敗後（stopj、印狀態）不直接結束，改為：提示人工處理現場 → Enter → 檢查夾爪已張開（POS ≤ 5）→
  讀目前姿勢（扣掉底座整圈偏移）寫 <--run>/home_req/<n>.req.json → 常駐規劃程序（w_plan_pp_r8d，oracle go_home、無物體）回 .plan.json（RViz 自動播）→
  印摘要 → Enter → servoj 回拍照 HOME（起點差 ≤ 0.5°）。輸入 q＝不回家直接結束。--auto 下這幾個提示照樣等。
原說明（v2）：real_r8_exec_v2.py — R8c 實機執行（SPEC_R8c_home_return.md §2）。
＝real_r8_exec.py，差別（使用者 12-16 定案）：
  1 讀關節＝real_r5_capture_v10.Stream（一條常開 30003 連線；舊法每筆 0.70 s，每段到位多等 ≥3.5 s）。
  2 不再走模擬 HOME：規劃起點已是拍照 HOME（w_plan_pp_r8c）；斷言軌跡起點＝--capture-plan 的 metadata.home_deg＝規劃紀錄 home.home_deg。
  3 閘門多一條 check_o.home.ok（規劃時以搬完後的場景算的回拍照 HOME 路徑）；計畫走完 → 走回家段 → 問使用者是否完成。
  4 失敗：stopj → 印姿勢、夾爪狀態 → 結束。不開爪、不倒退、不詢問；由使用者人工處理現場後跑 real_moveit_home.py 回家。
其餘（夾爪 POS／OBJ 檢查、pick 抬起後與 place 下降前檢查 OBJ、servoj×--scale、每段起點與目前姿勢差 ≤ 0.5°、--auto／--step）同 real_r8_exec.py。
⚠ 含實驗室 IP 的模組由環境變數 UR_IP 帶入；只在本機 commit，不 push。
用法（3090）：UR_IP=… python3 real_r8_exec_v2.py --plan <規劃紀錄 json> --meta <r6_input_meta.json> --session <名> [--scale 2] [--step]"""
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
import real_r5_capture_v6 as V6    # noqa: E402
import real_r5_capture_v10 as V10  # noqa: E402
from gripper_socket2 import Gripper  # noqa: E402
if "input" in vars(V6):            # v10 import 時把 V6.input 換成不等待（拍照用）；執行端不用 V6.input，移除以免誤用
    del V6.input

U = V6.U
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


def fail_home(a, g, shift, log, save, od):
    """失敗後回家（SPEC_R8c §7.3）：人工處理 → 常駐規劃程序規劃（無物體）→ 確認 → servoj。"""
    qd = Path(a.run).resolve() / "home_req"
    while True:
        ans = input(">>> 請人工處理現場（開爪、取下物體、清開手臂周圍），完成後按 Enter 規劃回拍照 HOME；輸入 q 不回家直接結束：").strip()
        if ans == "q":
            log["fail_home"] = "使用者選擇不回家"; save(); return
        st = g.state()
        if st["STA"] == 3 and st["POS"] <= 5:
            break
        print(f"    夾爪沒張開（STA={st['STA']}、POS={st['POS']}）：回家路徑以張爪模型規劃，請先開爪", flush=True)
    q = np.degrees(np.array(U.read_q()[0]) - shift)
    home = np.array(json.loads(Path(a.capture_plan).read_text())["metadata"]["home_deg"], float); dh = float(np.abs(q - home).max())
    if dh <= SEG_START_TOL_DEG:
        log["fail_home"] = dict(skipped="already_at_home", max_diff_deg=round(dh, 4)); save()
        print(f"    已在拍照 HOME（六軸最大差 {dh:.3f}° ≤ {SEG_START_TOL_DEG}°），不需回家、手臂不動。", flush=True); return
    qd.mkdir(exist_ok=True); n = len(list(qd.glob("*.req.json"))) + 1; f = qd / f"{n:03d}.req.json"; out = qd / f"{n:03d}.plan.json"
    f.write_text(json.dumps(dict(q_deg=q.round(6).tolist(), session=od.name))); t0 = time.time()
    while not out.exists():
        if time.time() - t0 > 60:
            raise TimeoutError(f"60 s 沒收到回家路徑（{out}）：常駐規劃程序還在嗎？")
        time.sleep(0.05)
    r = json.loads(out.read_text()); log["fail_home"] = {k: v for k, v in r.items() if k != "traj"}; save()
    if not r.get("ok"):
        raise RuntimeError(f"找不到回家路徑：{log['fail_home']}")
    gs = r["traj"][0]; pts = np.radians(np.array(gs["points"], float)) + shift; tms = np.array(gs["times"], float)
    print(f"    回家路徑：{len(pts)} 點、規劃 {tms[-1]:.1f} s ×{a.scale}＝{tms[-1] * a.scale:.1f} s（{time.time() - t0:.1f} s 取得；RViz 正在播放）。"
          f"⚠ 規劃時不放任何物體：請確認手臂周圍已清開。", flush=True)
    input(">>> 按 Enter 回拍照 HOME（Ctrl-C 取消、手臂不動）…")
    qn = np.array(U.read_q()[0]); d0 = float(np.degrees(np.abs(qn - pts[0])).max())
    if d0 > SEG_START_TOL_DEG:
        raise RuntimeError(f"目前姿勢與回家起點差 {d0:.2f}° > {SEG_START_TOL_DEG}°（規劃後手臂被移動過？）")
    pts[0] = qn
    rr = V6.run_segment_servo(pts, tms, "fail_home", a.scale); log["fail_home_exec"] = dict(rr)
    log["q_after_home_deg"] = np.degrees(np.array(U.read_q()[0])).round(4).tolist(); save()
    print(f"    已回拍照 HOME：{log['q_after_home_deg']}（{rr['t_exec']} s、偏離最大 {rr['max_dev_deg']}°）", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--plan", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--session", required=True); ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--step", action="store_true"); ap.add_argument("--run", required=True); ap.add_argument("--capture-plan", default=str(HERE / "runs" / "r5" / "planned_paths_real_f1214b.json"))
    a = ap.parse_args()
    global STEP
    STEP = a.step
    if a.scale < 1:
        raise RuntimeError("--scale 不可 < 1")
    od = HERE / "runs" / "r8exec" / a.session
    if od.exists():
        raise FileExistsError(od)
    HOME = [float(v) for v in json.loads(Path(a.capture_plan).read_text())["metadata"]["home_deg"]]
    R = json.loads(Path(a.plan).read_text())["task"]; last = R["rounds"][-1]; co = last["check_o"]
    need_correct = R.get("goal_pred") is not None      # 閘門同 real_r8_exec.py（goal 無解只要求可執行），另加 home.ok
    hm = co.get("home") or {}
    if not (R["executable"] and last["executable"] and co.get("trajectory") and ((R["correct"] and co["feasible"]) if need_correct else True) and hm.get("ok")):
        raise RuntimeError(f"規劃最後一輪不符執行條件（goal_pred={R.get('goal_pred')}、可執行={R['executable']}、正確={R['correct']}、回家路徑={hm.get('ok')}）")
    if R["home"].get("home_deg") != HOME:
        raise RuntimeError(f"規劃用的 HOME {R['home'].get('home_deg')} ≠ 拍照 HOME {HOME}（不是 w_plan_pp_r8c 規劃的？）")
    traj = co["trajectory"]
    if traj[0]["segments"][0]["points"][0] != HOME:
        raise RuntimeError(f"軌跡起點不是拍照 HOME：{traj[0]['segments'][0]['points'][0]}")
    home_segs = hm["traj"]
    Twb2 = np.array(json.loads(Path(a.meta).read_text())["Twb2"], float)
    S = V10.Stream(); U.read_q = S.read_q
    allp = np.radians(np.vstack([np.array(g["points"]) for s in traj for g in s["segments"] if g["kind"] != "gripper"] + [np.array(g["points"]) for g in home_segs]))
    q0 = np.array(U.read_q()[0]); t_read = datetime.datetime.now().isoformat(timespec="seconds")
    ks = [k for k in range(-2, 3) if np.abs(allp[:, 0] + 2 * math.pi * k).max() <= 2 * math.pi and np.abs(allp).max() <= 2 * math.pi + 1e-9]
    if not ks:
        raise RuntimeError("沒有整圈 k 讓整份路徑落在 ±360°")
    cap_home = np.radians(HOME)
    k = min(ks, key=lambda k_: abs(q0[0] - cap_home[0] - 2 * math.pi * k_)); shift = np.array([2 * math.pi * k, 0, 0, 0, 0, 0])
    cap_s = cap_home + shift
    e0 = float(np.degrees(np.abs(q0 - cap_s)).max())
    print(f"[0] 現場姿勢（{t_read}）{np.round(np.degrees(q0), 2).tolist()}；拍照 HOME（底座＋{360 * k}°）{np.round(np.degrees(cap_s), 2).tolist()}；最大差 {e0:.2f}°", flush=True)
    if e0 > START_TOL_DEG:
        raise RuntimeError(f"目前姿勢離拍照 HOME {e0:.2f}° > {START_TOL_DEG}°：請先回拍照 HOME（real_moveit_home.py）")
    od.mkdir(parents=True)
    log = dict(script="llm_label/real_robot/real_r8_exec_v4.py", spec="SPEC_R8c_home_return.md §7.10", run=str(Path(a.run).resolve()), task_type=R.get("type"), stage=R.get("stage"), mode="step" if a.step else "auto",
               plan=str(Path(a.plan).resolve()), meta=str(Path(a.meta).resolve()), capture_plan=str(Path(a.capture_plan).resolve()), home_deg=HOME,
               instruction=R["instruction"], final_plan=R["final_plan"], scale=a.scale, pan_shift_deg=360 * k, q_start_deg=np.degrees(q0).round(4).tolist(),
               host=socket.gethostname(), started=datetime.datetime.now().isoformat(timespec="seconds"), steps=[], ok=False)
    g = Gripper(U.UR_IP)

    def save():
        log["read_stream"] = dict(packets=S.packets, calls=len(S.calls))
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

    def arm(gs, tag, n):
        pts = np.radians(np.array(gs["points"])) + shift; tms = np.array(gs["times"], float)
        qn = np.array(U.read_q()[0]); d0 = float(np.degrees(np.abs(qn - pts[0])).max())
        if d0 > SEG_START_TOL_DEG:
            raise RuntimeError(f"{tag}：起點與目前姿勢差 {d0:.2f}° > {SEG_START_TOL_DEG}°")
        pts[0] = qn
        desc = f"終點關節 {np.round(np.degrees(pts[-1]), 2).tolist()}、指尖 z {tip_z(Twb2, np.degrees(pts[-1] - shift))} m、規劃×{a.scale}＝{tms[-1] * a.scale:.1f} s、{len(pts)} 點"
        ask(f"[{n}] {tag}：{desc}")
        r = V6.run_segment_servo(pts, tms, tag, a.scale); log["steps"].append(dict(r)); save()
        print(f"    到位 {r['t_exec']} s、偏離最大 {r['max_dev_deg']}°", flush=True)

    try:
        st = g.state()
        if st["STA"] != 3:
            raise RuntimeError(f"夾爪未啟動 {st}")
        ask("[1] 夾爪全開（POS 0）")
        r = grip(0, 3, "open_start")
        if r["pos"] > 5:
            raise RuntimeError("夾爪沒有全開")
        n = 2
        for s in traj:
            act = s["action"]
            for gi, gs in enumerate(s["segments"]):
                tag = f"{act}#{gi}:{gs['kind']}"
                if gs["kind"] == "gripper":
                    if gs["finger_to"] > gs["finger_from"]:
                        ask(f"[{n}] {tag}：合爪（POS 255、SPE {G_SPE}、FOR {G_FOR}），需 OBJ 2")
                        grip(255, 2, tag)
                    else:
                        check_obj(f"{tag}（開爪前）")
                        ask(f"[{n}] {tag}：開爪（POS 0）")
                        grip(0, 3, tag)
                else:
                    arm(gs, tag, n)
                    if act.startswith("pick") and gi == len(s["segments"]) - 1:
                        check_obj(f"{tag}（抬起後）")
                    if act.startswith("place") and gs["kind"] == "rrt":
                        check_obj(f"{tag}（下降前）")
                n += 1
        for hi, gs in enumerate(home_segs):
            arm(gs, f"home#{hi}:{gs['kind']}（回拍照 HOME）", n); n += 1
        log.update(ok=True, q_end_deg=np.degrees(np.array(U.read_q()[0])).round(4).tolist()); save()
        ans = input(f"\n>>> 任務「{R['instruction']}」有沒有完成？輸入 y / n / 其他描述：").strip()
        log.update(user_judgement=ans, finished=datetime.datetime.now().isoformat(timespec="seconds")); save()
        print(f"→ {od / 'run.json'}（已回拍照 HOME）", flush=True)
    except BaseException as e:
        log.update(error=repr(e), failed_at=datetime.datetime.now().isoformat(timespec="seconds"), failed_traj=V6.FAILED_TRAJ[:2]); save()
        try:
            U.send_script("stopj(2.0)\n")
        except Exception as e2:   # noqa: BLE001
            log["stopj_error"] = repr(e2)
        try:
            q = np.degrees(np.array(U.read_q()[0])).round(2).tolist()
        except Exception as e3:   # noqa: BLE001
            q = f"讀不到：{e3!r}"
        try:
            gst = g.state()
        except Exception as e4:   # noqa: BLE001
            gst = f"讀不到：{e4!r}"
        log.update(q_fail_deg=q, gripper_fail=gst); save()
        print(f"\n!!! 失敗：{e!r}\n    手臂已停（stopj）。目前姿勢 {q}；夾爪 {gst}", flush=True)
        try:
            fail_home(a, g, shift, log, save, od)
        except BaseException as e5:   # noqa: BLE001
            log["fail_home_error"] = repr(e5); save()
            try:
                U.send_script("stopj(2.0)\n")
            except Exception:   # noqa: BLE001
                pass
            print(f"!!! 失敗後回家未完成：{e5!r}（手臂停在原地；可另跑 real_moveit_home.py）", flush=True)
        raise
    finally:
        g.close_sock()


if __name__ == "__main__":
    main()
