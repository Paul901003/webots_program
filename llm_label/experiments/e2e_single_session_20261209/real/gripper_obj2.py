#!/usr/bin/env python3
"""gripper_obj2.py — SPEC_stage5_real_robot.md R2 補驗（使用者 2026-12-09「好」）。★ 新檔。只動夾爪，手臂不動。
目的：驗證「夾到物體時 OBJ＝2」（Robotiq gOBJ：閉合時碰到物體停），對應模擬 detect_grip 的 "object"。
步驟（每步按 Enter；q 中止）：1. 讀狀態（需已啟動 STA 3）  2. 全合 POS 255（碰到物體會停）→ 記 OBJ、POS  3. 全開 POS 0。
SPE 0、FOR 50（低速低力）。輸出 runs/gripper_obj2_<tag>.json（已存在 raise）。
用法：gripper_obj2.py <tag> [--ip $UR_IP] [--obj-name 名稱]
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

SPE, FOR = 0, 50


def ask(msg):
    if input(f"\n>>> {msg}［Enter 執行／q 中止］ ").strip().lower() == "q":
        raise SystemExit("使用者中止")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--ip", default=os.environ.get("UR_IP"), required=not os.environ.get("UR_IP")); ap.add_argument("--obj-name", default=None); a = ap.parse_args()
    out = Path(__file__).resolve().parent / "runs" / f"gripper_obj2_{a.tag}.json"
    if out.exists():
        raise SystemExit(f"[FAIL] {out} 已存在")
    R = dict(script=str(Path(__file__).resolve()), spec="SPEC_stage5_real_robot.md R2 補驗 OBJ 2", when=datetime.datetime.now().isoformat(timespec="seconds"),
             host=socket.gethostname(), ip=a.ip, spe=SPE, force=FOR, obj_name=a.obj_name, steps=[])
    g = Gripper(a.ip)
    try:
        R["state_before"] = g.state(); print("== 目前狀態", R["state_before"])
        if R["state_before"]["STA"] != 3:
            raise RuntimeError("夾爪未啟動（STA≠3），先跑 gripper_r2b.py 步驟1")
        ask("把物體放在兩指之間（手指不要在指間），準備好後閉合")
        obj, pos, t = g.move(255, SPE, FOR); R["steps"].append(dict(step="close_on_object", cmd=255, obj=obj, pos=pos, sec=t)); print(f"OBJ={obj} POS={pos} {t}s")
        ask("張開（POS 0），請扶住物體")
        obj, pos, t = g.move(0, SPE, FOR); R["steps"].append(dict(step="open", cmd=0, obj=obj, pos=pos, sec=t)); print(f"OBJ={obj} POS={pos} {t}s")
        R["ok"] = True
    except BaseException as e:
        R["ok"] = False; R["error"] = f"{type(e).__name__}: {e}"; raise
    finally:
        g.close_sock(); out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(R, ensure_ascii=False, indent=1)); print(f"→ {out}（ok={R.get('ok')}）")
        print(json.dumps(R["steps"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
