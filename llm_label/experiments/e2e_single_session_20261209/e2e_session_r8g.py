#!/usr/bin/env python3
"""e2e_session_r8g.py — ＝e2e_session_r8f.py，唯一差別：main worker 換 workers/main_worker_real_v3.py（6_sem_cluster 加速、結果不變；★ 新檔 2026-12-16，SPEC §7.13，r8f 不改）。
做法：程式本體＝e2e_session_r8f.py 逐字（讀 e2e_session_r8e.py 原文再加替換），只在 r8f 加的那項之前多加一項 main_worker_real_v2→v3，並換 session_meta.script。
原說明：e2e_session_r8f.py — ＝e2e_session_r8e.py，唯一差別：move_group 啟動殼換 run_with_move_group_range_bracket_v3.sh（關閉直接 SIGKILL，0.07 s；v2 SIGINT 後 segfault 要 14–16 s）。
★ 新檔 2026-12-16（SPEC_R8c_home_return.md §7.11），r8e 不改。做法：讀 e2e_session_r8e.py 原文，在它加給 r8d 的替換清單開頭再加一項（套在 e2e_session_r8b.py 上，斷言恰好一次），並換 session_meta.script。"""
from pathlib import Path
D = Path(__file__).resolve().parent / "e2e_session_r8e.py"
s = D.read_text()
for old, new in (("EXTRA = '''REP = [\n", "EXTRA = '''REP = [\n (\"\"\"(\"main\", \"main_worker_real_v2.py\")\"\"\", \"\"\"(\"main\", \"main_worker_real_v3.py\")\"\"\"),\n (\"\"\"\"./run_with_move_group_range_bracket_v2.sh\",\"\"\", \"\"\"\"./run_with_move_group_range_bracket_v3.sh\",\"\"\"),\n"),
                 ("'e2e_session_r8e.py\", spec=\"SPEC_R8c_home_return.md §7.9\"'", "'e2e_session_r8g.py\", spec=\"SPEC_R8c_home_return.md §7.13\"'")):
    if s.count(old) != 1:
        raise SystemExit(f"e2e_session_r8e.py 找不到恰好一處：{old[:60]!r}")
    s = s.replace(old, new)
exec(compile(s, str(D), "exec"), {"__name__": "__main__", "__file__": str(D)})
