#!/usr/bin/env python3
"""e2e_session_r8j.py — ＝e2e_session_r8i.py，唯一差別：main worker 換 workers/main_worker_real_v6.py（9_merge_bbox 改用既有 12-10 長框加速版 pred_bbox_grow_fast.py，結果不變）。
★ 新檔 2026-12-16（SPEC_R8c_home_return.md §7.17），r8i 不改。
做法：在 r8i 之外再包一層 compile：r8i（含 r8h） 對最終 e2e_session_r8b.py 原始碼套完它的替換後，本檔再換兩處（各斷言恰好一次）。"""
import builtins
from pathlib import Path
HERE = Path(__file__).resolve().parent
REP = [('("main", "main_worker_real_v5.py")', '("main", "main_worker_real_v6.py")'),
       ('e2e_session_r8i.py", spec="SPEC_R8c_home_return.md §7.16"', 'e2e_session_r8j.py", spec="SPEC_R8c_home_return.md §7.17"')]
_compile = builtins.compile; DONE = []


def compile_r8j(src, filename, mode, *a, **k):
    if isinstance(src, str) and str(filename).endswith("/e2e_session_r8b.py"):
        if DONE:
            raise RuntimeError("e2e_session_r8b.py 被編譯第二次")
        for old, new in REP:
            if src.count(old) != 1:
                raise SystemExit(f"r8j：最終原始碼找不到恰好一處：{old[:70]!r}（{src.count(old)} 處）")
            src = src.replace(old, new)
        DONE.append(1)
    return _compile(src, filename, mode, *a, **k)


builtins.compile = compile_r8j
H = HERE / "e2e_session_r8i.py"
exec(_compile(H.read_text(), str(H), "exec"), {"__name__": "__main__", "__file__": str(H)})
