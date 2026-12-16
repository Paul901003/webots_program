#!/usr/bin/env python3
"""gripper_r2b.py — 同 gripper_r2.py（R2），只改：夾爪轉接改用 gripper_socket2（SET 回 ack 無換行，見該檔說明）、速度可用 --spe（使用者要求慢一點）。★ 新檔（2026-12-09）。只動夾爪，手臂不動（不連 30001–30004、不送 URScript）。
步驟（每步送出前按 Enter；輸入 q 中止）：
  1. 讀狀態；SET ACT 1 啟動（Robotiq 啟動時會自動全開全閉一次校正），等 STA＝3。
  2. 空爪閉合（POS 255）→ 記 OBJ、POS（H2：空爪閉到底應為 OBJ 3）；再全開（POS 0）。
  3. 換算：依序 POS 0、50、100、150、200、230、255，每點到位後請使用者輸入尺量的指尖內側開口（mm；直接 Enter＝不量）。
  4. 結束停在全開（POS 0），夾爪保持啟動。
速度 SPE 64、力 FOR 50（低值；空爪不夾物）。輸出 runs/gripper_r2b_<tag>.json（已存在 raise）；--spe 預設 64。
用法：gripper_r2b.py <tag> [--ip $UR_IP] [--spe 0–255]
"""
import os
import argparse
import datetime
import json
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gripper_socket2 import Gripper  # noqa: E402

SPE, FOR = 64, 50
POINTS = [0, 50, 100, 150, 200, 230, 255]


def ask(msg):
    r = input(f"\n>>> {msg}［Enter 執行／q 中止］ ").strip().lower()
    if r == "q":
        raise SystemExit("使用者中止")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--ip", default=os.environ.get("UR_IP"), required=not os.environ.get("UR_IP")); ap.add_argument("--spe", type=int, default=SPE); a = ap.parse_args()
    spe = a.spe
    out = Path(__file__).resolve().parent / "runs" / f"gripper_r2b_{a.tag}.json"
    if out.exists():
        raise SystemExit(f"[FAIL] {out} 已存在")
    R = dict(script=str(Path(__file__).resolve()), spec="SPEC_stage5_real_robot.md R2", when=datetime.datetime.now().isoformat(timespec="seconds"),
             host=socket.gethostname(), ip=a.ip, spe=spe, force=FOR, steps=[])
    g = Gripper(a.ip)
    try:
        R["state_before"] = g.state(); print("== 目前狀態", R["state_before"])
        ask("步驟1：啟動夾爪（會自動全開全閉一次）")
        R["activate_s"] = g.activate(); R["state_after_activate"] = g.state(); print("啟動完成", R["activate_s"], "s", R["state_after_activate"])
        ask("步驟2a：空爪閉合到 POS 255")
        obj, pos, t = g.move(255, spe, FOR); R["steps"].append(dict(step="empty_close", cmd=255, obj=obj, pos=pos, sec=t)); print(f"OBJ={obj} POS={pos} {t}s")
        ask("步驟2b：全開到 POS 0")
        obj, pos, t = g.move(0, spe, FOR); R["steps"].append(dict(step="open", cmd=0, obj=obj, pos=pos, sec=t)); print(f"OBJ={obj} POS={pos} {t}s")
        for p in POINTS:
            ask(f"步驟3：移到 POS {p}")
            obj, pos, t = g.move(p, spe, FOR)
            w = input(f"OBJ={obj} POS={pos} {t}s。請量指尖內側開口 mm（Enter＝不量）： ").strip()
            R["steps"].append(dict(step="calib", cmd=p, obj=obj, pos=pos, sec=t, width_mm=float(w) if w else None))
        ask("步驟4：回全開 POS 0 結束")
        obj, pos, t = g.move(0, spe, FOR); R["steps"].append(dict(step="final_open", cmd=0, obj=obj, pos=pos, sec=t))
        R["state_end"] = g.state(); R["ok"] = True
    except BaseException as e:
        R["ok"] = False; R["error"] = f"{type(e).__name__}: {e}"; raise
    finally:
        g.close_sock(); out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(R, ensure_ascii=False, indent=1)); print(f"→ {out}（ok={R.get('ok')}）")
        print(json.dumps(R["steps"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
