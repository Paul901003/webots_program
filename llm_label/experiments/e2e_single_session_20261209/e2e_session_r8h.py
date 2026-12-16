#!/usr/bin/env python3
"""e2e_session_r8h.py — ＝e2e_session_r8g.py，差別三處（★ 新檔 2026-12-16，SPEC_R8c_home_return.md §7.15；r8g 不改）：
  1. main worker 換 workers/main_worker_real_v4.py（7_graph、9_merge_bbox 也換加速版，結果不變）。
  2. 規劃程序換 wrap/w_plan_pp_r8e.py（move_group 參數檢查在預熱時先做）。
  3. SAM、MVS 用完後改在背景執行緒關閉（原本主流程等 0.42／0.57 s 才往下）；plan_ready 後關 worker 前、及 finally 內都先 join。
     sam_closed／mvs_closed 標記改由背景執行緒在關完時打，附 sec＝關閉秒數。
做法：r8g 一路 exec 到最後一層 compile(…, ".../e2e_session_r8b.py") 時，先對該原始碼套下列替換（各斷言恰好一次）再編譯；其餘逐字＝r8g。"""
import builtins
from pathlib import Path
HERE = Path(__file__).resolve().parent
REP = [
    ('("main", "main_worker_real_v3.py")', '("main", "main_worker_real_v4.py")'),
    ('str(HERE / "wrap/w_plan_pp_r8d.py")', 'str(HERE / "wrap/w_plan_pp_r8e.py")'),
    ('        ws.pop("sam").close(); clk.mark("sam_closed")\n', '        _bg_close(ws.pop("sam"), "sam_closed")\n'),
    ('        ws.pop("mvs").close(); clk.mark("mvs_closed")\n', '        _bg_close(ws.pop("mvs"), "mvs_closed")\n'),
    ('    # ── t0 前：', '''    BG = []

    def _bg_close(w, ev):
        def f():
            t_ = time.time(); w.close(); clk.mark(ev, sec=round(time.time() - t_, 3))
        th = threading.Thread(target=f, daemon=True); th.start(); BG.append(th)

    # ── t0 前：'''),
    ('        for w in ws.values():\n            w.close()\n        ws.clear(); clk.mark("workers_closed"); save()\n',
     '        for th in BG:\n            th.join(timeout=60)\n        for w in ws.values():\n            w.close()\n        ws.clear(); clk.mark("workers_closed"); save()\n'),
    ('        for w in ws.values():\n            w.close()\n        M["move_group_left"]',
     '        for th in BG:\n            th.join(timeout=60)\n        for w in ws.values():\n            w.close()\n        M["move_group_left"]'),
    ('e2e_session_r8g.py", spec="SPEC_R8c_home_return.md §7.13"', 'e2e_session_r8h.py", spec="SPEC_R8c_home_return.md §7.15"'),
]
_compile = builtins.compile; DONE = []


def compile_r8h(src, filename, mode, *a, **k):
    if isinstance(src, str) and str(filename).endswith("/e2e_session_r8b.py"):
        if DONE:
            raise RuntimeError("e2e_session_r8b.py 被編譯第二次")
        for old, new in REP:
            if src.count(old) != 1:
                raise SystemExit(f"r8h：最終原始碼找不到恰好一處：{old[:70]!r}（{src.count(old)} 處）")
            src = src.replace(old, new)
        DONE.append(1)
    return _compile(src, filename, mode, *a, **k)


builtins.compile = compile_r8h
G = HERE / "e2e_session_r8g.py"
exec(_compile(G.read_text(), str(G), "exec"), {"__name__": "__main__", "__file__": str(G)})
