#!/usr/bin/env python3
"""gripper_socket2.py — Robotiq 2F-140 經控制器 URCap socket（port 63352，ASCII）的轉接層（SPEC_stage5_real_robot.md §2）。★ 新檔（2026-12-09）。
協定依使用者範例 UR_function.py:136-196。2026-12-09 實機實測（URCap socket，3090→$UR_IP）：GET 回「<變數> <值>\n」（有換行）、
SET 回 b"ack"（**沒有換行**，0.001 s）→ 舊版 gripper_socket.py 用 readline 讀 SET 會卡到逾時（r2_1／r2_2 失敗原因）；本檔改用 recv 緩衝：GET 讀到換行、SET 讀滿 3 位元組。
任何非預期回應、逾時一律 raise（不重試、不 fallback）。只用標準函式庫。
OBJ 語意（Robotiq 2F 手冊 gOBJ；R2 實測驗證）：0＝移動中、1＝張開時碰到物體停、2＝閉合時碰到物體停、3＝到達指令位置（沒碰到東西）。
STA：0＝重置、1＝啟動中、3＝啟動完成。
"""
import socket
import time

PORT = 63352
TIMEOUT = 2.0


class Gripper:
    def __init__(self, ip, port=PORT):
        self.s = socket.create_connection((ip, port), timeout=TIMEOUT); self.s.settimeout(TIMEOUT); self.buf = b""

    def close_sock(self):
        self.s.close()

    def _cmd(self, line):
        """GET：讀到 \\n；SET：讀滿 3 位元組（ack 無換行）。多收的位元組留在緩衝給下一次。"""
        self.s.sendall((line + "\n").encode()); is_set = line.startswith("SET ")
        while True:
            if is_set and len(self.buf) >= 3:
                r, self.buf = self.buf[:3], self.buf[3:]; break
            if not is_set and b"\n" in self.buf:
                r, _, self.buf = self.buf.partition(b"\n"); break
            d = self.s.recv(1024)
            if not d:
                raise RuntimeError(f"夾爪連線關閉：{line}")
            self.buf += d
        r = r.decode("utf8", "replace").strip()
        if not r:
            raise RuntimeError(f"夾爪無回應：{line}")
        return r

    def get(self, var):
        r = self._cmd(f"GET {var}"); k, _, v = r.partition(" ")
        if k != var or not v.strip().isdigit():
            raise RuntimeError(f"GET {var} 回應不符：{r!r}")
        return int(v)

    def set(self, var, val):
        r = self._cmd(f"SET {var} {int(val)}")
        if r != "ack":
            raise RuntimeError(f"SET {var} {val} 回應不是 ack：{r!r}")

    def state(self):
        return {k: self.get(k) for k in ("ACT", "GTO", "STA", "OBJ", "FLT", "POS", "PRE", "SPE", "FOR")}

    def activate(self, timeout=20.0):
        self.set("ACT", 1); t0 = time.time()
        while self.get("STA") != 3:
            if time.time() - t0 > timeout:
                raise RuntimeError(f"啟動逾時 {timeout}s，狀態 {self.state()}")
            time.sleep(0.1)
        return round(time.time() - t0, 3)

    def move(self, pos, spe, force, timeout=10.0):
        """送到 pos（0＝全開、255＝全閉），等 OBJ≠0 且 PRE＝pos。回傳 (OBJ, POS, 秒)。"""
        if self.get("STA") != 3:
            raise RuntimeError("夾爪未啟動（STA≠3）")
        for k, v in (("SPE", spe), ("FOR", force), ("POS", pos)):
            if not 0 <= int(v) <= 255:
                raise ValueError(f"{k}={v} 超出 0–255")
            self.set(k, v)
        self.set("GTO", 1); t0 = time.time(); time.sleep(0.05)
        while True:
            pre, obj = self.get("PRE"), self.get("OBJ")
            if pre == int(pos) and obj != 0:
                break
            if time.time() - t0 > timeout:
                raise RuntimeError(f"移動逾時 {timeout}s，狀態 {self.state()}")
            time.sleep(0.05)
        flt = self.get("FLT")
        if flt != 0:
            raise RuntimeError(f"夾爪故障 FLT={flt}")
        return obj, self.get("POS"), round(time.time() - t0, 3)
