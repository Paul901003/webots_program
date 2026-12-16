#!/usr/bin/env python3
"""probe_net_gripper.py — SPEC_stage5_real_robot.md R0／R1（使用者 2026-12-09「好」）。★ 新檔。只讀：不送任何 SET／動作指令，手臂與夾爪都不會動。
R0：本機網卡 IPv4、對手臂各埠 TCP 連線（29999 dashboard、30001–30004、63352 Robotiq URCap socket、502 Modbus）。
    Dashboard 只送查詢：PolyscopeVersion、robotmode、safetystatus、is in remote control、get loaded program、programState。
R1：63352 只送 GET：ACT、GTO、STA、OBJ、FLT、POS、PRE、SPE、FOR（Robotiq URCap socket 協定；回應原文照存，不解讀成功與否以外的意義）。
只用標準函式庫（3090 原生 python3 即可）。輸出 runs/probe_<tag>.json（已存在 raise）。
用法：probe_net_gripper.py <tag> [--ip $UR_IP]（IP 預設取自範例 UR_connect_test.py:4）
"""
import os
import argparse
import datetime
import json
import socket
import subprocess
import sys
from pathlib import Path

PORTS = [29999, 30001, 30002, 30003, 30004, 63352, 502]
DASH_Q = ["PolyscopeVersion", "robotmode", "safetystatus", "is in remote control", "get loaded program", "programState"]
GRIP_Q = ["GET ACT", "GET GTO", "GET STA", "GET OBJ", "GET FLT", "GET POS", "GET PRE", "GET SPE", "GET FOR"]
TIMEOUT = 2.0


def tcp_ok(ip, port):
    try:
        with socket.create_connection((ip, port), timeout=TIMEOUT):
            return dict(port=port, ok=True)
    except OSError as e:
        return dict(port=port, ok=False, err=f"{type(e).__name__}: {e}")


def readline(f):
    line = f.readline()
    return line.decode("utf8", "replace").rstrip("\r\n")


def dashboard(ip):
    out = dict(ok=False)
    try:
        with socket.create_connection((ip, 29999), timeout=TIMEOUT) as s:
            s.settimeout(TIMEOUT); f = s.makefile("rb")
            out["banner"] = readline(f); out["replies"] = {}
            for q in DASH_Q:
                s.sendall((q + "\n").encode()); out["replies"][q] = readline(f)
            out["ok"] = True
    except OSError as e:
        out["err"] = f"{type(e).__name__}: {e}"
    return out


def gripper(ip):
    out = dict(ok=False, replies={})
    try:
        with socket.create_connection((ip, 63352), timeout=TIMEOUT) as s:
            s.settimeout(TIMEOUT); f = s.makefile("rb")
            for q in GRIP_Q:
                assert q.startswith("GET "), q          # 防呆：只准查詢
                s.sendall((q + "\n").encode())
                try:
                    out["replies"][q] = readline(f)
                except socket.timeout:
                    out["replies"][q] = None
            out["ok"] = True
    except OSError as e:
        out["err"] = f"{type(e).__name__}: {e}"
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--ip", default=os.environ.get("UR_IP"), required=not os.environ.get("UR_IP")); a = ap.parse_args()
    out = Path(__file__).resolve().parent / "runs" / f"probe_{a.tag}.json"
    if out.exists():
        raise SystemExit(f"[FAIL] {out} 已存在")
    R = dict(script=str(Path(__file__).resolve()), spec="SPEC_stage5_real_robot.md R0/R1", when=datetime.datetime.now().isoformat(timespec="seconds"),
             host=socket.gethostname(), ip=a.ip,
             local_ipv4=subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True, text=True).stdout.split("\n"))
    print(f"== 主機 {R['host']}，目標 {a.ip}")
    print("== 本機 IPv4：", [l.split()[3] for l in R["local_ipv4"] if len(l.split()) > 3])
    R["ports"] = [tcp_ok(a.ip, p) for p in PORTS]
    for p in R["ports"]:
        print(f"  埠 {p['port']:5d}：{'通' if p['ok'] else '不通 ' + p['err']}")
    R["dashboard"] = dashboard(a.ip) if R["ports"][0]["ok"] else dict(ok=False, err="29999 不通，略過")
    print("== Dashboard：", json.dumps(R["dashboard"], ensure_ascii=False, indent=1))
    R["gripper"] = gripper(a.ip) if any(p["port"] == 63352 and p["ok"] for p in R["ports"]) else dict(ok=False, err="63352 不通，略過")
    print("== 夾爪（只 GET）：", json.dumps(R["gripper"], ensure_ascii=False, indent=1))
    out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    print(f"→ {out}")


if __name__ == "__main__":
    sys.exit(main())
