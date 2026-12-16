#!/usr/bin/env python3
"""e2e_session_r8i.py — ＝e2e_session_r8h.py，唯一差別：main worker 換 workers/main_worker_real_v5.py（6_sem_cluster、7_graph 遮罩重疊改多格編號，結果不變）。
★ 新檔 2026-12-16（SPEC_R8c_home_return.md §7.16、RESULT_mask_overlap_methods_20261216.md），r8h 不改。
做法：在 r8h 之外再包一層 compile：r8h 對最終 e2e_session_r8b.py 原始碼套完它的替換後，本檔再換兩處（各斷言恰好一次）。"""
import builtins
from pathlib import Path
HERE = Path(__file__).resolve().parent
REP = [('("main", "main_worker_real_v4.py")', '("main", "main_worker_real_v5.py")'),
       ('e2e_session_r8h.py", spec="SPEC_R8c_home_return.md §7.15"', 'e2e_session_r8i.py", spec="SPEC_R8c_home_return.md §7.16"')]
_compile = builtins.compile; DONE = []


def compile_r8i(src, filename, mode, *a, **k):
    if isinstance(src, str) and str(filename).endswith("/e2e_session_r8b.py"):
        if DONE:
            raise RuntimeError("e2e_session_r8b.py 被編譯第二次")
        for old, new in REP:
            if src.count(old) != 1:
                raise SystemExit(f"r8i：最終原始碼找不到恰好一處：{old[:70]!r}（{src.count(old)} 處）")
            src = src.replace(old, new)
        DONE.append(1)
    return _compile(src, filename, mode, *a, **k)


builtins.compile = compile_r8i
H = HERE / "e2e_session_r8h.py"
exec(_compile(H.read_text(), str(H), "exec"), {"__name__": "__main__", "__file__": str(H)})
