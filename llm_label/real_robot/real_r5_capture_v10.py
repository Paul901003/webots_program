#!/usr/bin/env python3
"""real_r5_capture_v10.py — ＝real_r5_capture_v9.py，唯一差別：讀關節改成「一條常開連線」（SPEC_R8b_overlap_timeline.md §8）。★ 新檔（2026-12-16）。v6–v9 不動。
依據（r6a1 run.json）：v6 的 U.read_q（real_jog_urscript_v2.py:32）每次重開 30003 連線，實測每筆間隔 0.70 s（迴圈本意 0.05 s）
  → 到位判定（連續 5 筆 < 0.1°）≈3.5 s、拍照前後各讀一次 ≈1.3 s、偏離路徑檢查每 0.7 s 才一次；每段實際比規劃×scale 多 6–8 s。
做法：背景執行緒開一條 30003 連線持續收即時封包（格式同 read_q：4 byte 長度＋封包；q_actual＝bytes 252:300 六個 big-endian double），保存最新一筆；
  V6.U.read_q 換成「回傳最新一筆」（回傳格式同原本 (q list, 封包長度)）。最新一筆超過 0.5 s 沒更新、或連線斷 → raise（v6 外層會送 stopj）。
  其他全部照 v6：到位＝連續 5 筆 < 0.1°（每筆間隔變成 v6 迴圈的 sleep 0.05 s → 約 0.25 s）、拍照前 sleep 0.5 s、偏離 3° 急停、送 URScript 仍用 U.send_script。
另寫 <session>/read_stream.json：收到的封包數、read_q 呼叫次數與呼叫間隔統計（驗證用）。⚠ 含實驗室 IP 的模組由環境變數 UR_IP 帶入；只在本機 commit，不 push。
用法：UR_IP=… python3 real_r5_capture_v10.py --session <名> --plan runs/r5/planned_paths_real_f1214b.json [--test]
"""
import json
import socket
import struct
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_gripper_open as GO  # noqa: E402
import real_r5_capture_v6 as V6  # noqa: E402
V6.input = lambda msg="": print(msg.rstrip() + "（R8：已由開始前的 Enter 確認，不再等待）", flush=True)
U = V6.U
STALE_S = 0.5


class Stream:
    def __init__(self):
        self.lock = threading.Lock(); self.q = None; self.n = None; self.t = 0.0; self.err = None; self.packets = 0; self.calls = []; self.stop = False
        self.sock = socket.create_connection((U.UR_IP, U.PORT), timeout=5)
        threading.Thread(target=self.loop, daemon=True).start()
        t0 = time.time()
        while self.q is None:
            if self.err or time.time() - t0 > 5:
                raise RuntimeError(f"30003 常開連線 5 s 內沒收到封包：{self.err}")
            time.sleep(0.01)

    def _recv(self, k):
        b = b""
        while len(b) < k:
            c = self.sock.recv(k - len(b))
            if not c:
                raise RuntimeError("30003 連線中斷")
            b += c
        return b

    def loop(self):
        try:
            while not self.stop:
                head = self._recv(4); n = struct.unpack("!i", head)[0]; body = head + self._recv(n - 4)
                if n < 300:
                    raise RuntimeError(f"封包長度 {n} < 300")
                q = list(struct.unpack("!6d", body[252:300]))
                with self.lock:
                    self.q, self.n, self.t = q, n, time.time(); self.packets += 1
        except Exception as e:   # noqa: BLE001
            self.err = f"{type(e).__name__}: {e}"

    def read_q(self):
        now = time.time()
        with self.lock:
            q, n, t, err = self.q, self.n, self.t, self.err
        if err:
            raise RuntimeError(f"30003 常開連線錯誤：{err}")
        if now - t > STALE_S:
            raise RuntimeError(f"最新關節封包已 {now - t:.2f} s 沒更新")
        self.calls.append(now)
        return list(q), n


if __name__ == "__main__":
    sess = sys.argv[sys.argv.index("--session") + 1]
    od = HERE / "runs" / "r5" / sess
    if od.exists():
        raise FileExistsError(od)
    rec = GO.ensure_open(); code = 0
    S = Stream(); U.read_q = S.read_q
    t_start = time.time()
    try:
        V6.main()
    except SystemExit as e:
        code = e.code
    S.stop = True
    if od.exists():
        (od / "gripper_open.json").write_text(json.dumps(dict(script="real_r5_capture_v10.py", argv=sys.argv, gripper=rec), indent=1, ensure_ascii=False))
        dt = [b - a for a, b in zip(S.calls, S.calls[1:])]
        (od / "read_stream.json").write_text(json.dumps(dict(script="real_r5_capture_v10.py", packets=S.packets, wall_s=round(time.time() - t_start, 2),
                                                              packets_per_s=round(S.packets / max(time.time() - t_start, 1e-9), 1), read_q_calls=len(S.calls),
                                                              call_dt_median_s=round(sorted(dt)[len(dt) // 2], 4) if dt else None, call_dt_max_s=round(max(dt), 4) if dt else None,
                                                              error=S.err), indent=1, ensure_ascii=False))
        print(f"→ {od / 'gripper_open.json'}、read_stream.json（封包 {S.packets}、read_q {len(S.calls)} 次）")
    sys.exit(code)
