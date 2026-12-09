#!/usr/bin/env python3
"""gso_keys.py — 在終端機按單鍵切換 worlds/gso_review2.wbt 的物體（不用按 Enter）。★ 新檔 2026-12-09。
原因：使用者回報 Webots 3D 畫面按 N/P 沒反應，而 gso_go.sh（寫 data/assets/gso/_review_cmd）已確認可切換；本程式同樣寫該檔。
按鍵：n 下一個、p 上一個、數字＋Enter 跳到該序號、q 離開。只寫 _review_cmd，不碰 CSV。
"""
import sys, termios, tty
from pathlib import Path
CMD = Path("/home/cho/webots_program/data/assets/gso/_review_cmd")


def send(c):
    CMD.write_text(c + "\n"); print(f"\r→ {c}      ", end="", flush=True)


fd = sys.stdin.fileno(); old = termios.tcgetattr(fd); buf = ""
print("n 下一個｜p 上一個｜數字＋Enter 跳號｜q 離開")
try:
    tty.setcbreak(fd)
    while True:
        ch = sys.stdin.read(1).lower()
        if ch == "q":
            break
        if ch in ("n", "p"):
            buf = ""; send(ch)
        elif ch.isdigit():
            buf += ch; print(f"\r跳到 {buf}   ", end="", flush=True)
        elif ch in ("\n", "\r") and buf:
            send(buf); buf = ""
finally:
    termios.tcsetattr(fd, termios.TCSADRAIN, old); print()
