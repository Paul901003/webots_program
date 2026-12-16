#!/usr/bin/env python3
"""e2e_session_r8e.py — ＝e2e_session_r8d.py，唯一差別：感知模型用完就關（★ 新檔 2026-12-16，r8d 不改；SPEC_R8c_home_return.md §7.9）。
依據：r8b/r8d 的 sam、mvs 常駐模型在 :139（12 張分割完）、:143（4_mvs）之後不再使用，卻留到規劃完（:177／r8d plan_ready 後）才關，
各佔 5.63／4.52 GiB；本機 12 GB 卡兩次在 main 的 6_sem_cluster OOM（只差 38 MiB）。
做法：讀 e2e_session_r8d.py 原文，在它的替換清單 REP 開頭再加兩項（套在 e2e_session_r8b.py 上，各斷言恰好一次），並把 session_meta.script 換成本檔：
  1. sam_all_done 之後：ws.pop("sam").close()，標記 sam_closed
  2. 4_mvs 之後：ws.pop("mvs").close()，標記 mvs_closed
其餘（預熱、常駐規劃、plan_ready、session_stop、清理）全同 r8d。"""
from pathlib import Path
D = Path(__file__).resolve().parent / "e2e_session_r8d.py"
s = D.read_text()
EXTRA = '''REP = [
 ("""        M["sam"] = [ws["sam"].result("seg") for _ in range(12)]; clk.mark("sam_all_done")
""", """        M["sam"] = [ws["sam"].result("seg") for _ in range(12)]; clk.mark("sam_all_done")
        ws.pop("sam").close(); clk.mark("sam_closed")
"""),
 ("""        R["4_mvs"] = ws["mvs"].call("4_mvs", cmd="mvs", run=str(run), scene=sc)
""", """        R["4_mvs"] = ws["mvs"].call("4_mvs", cmd="mvs", run=str(run), scene=sc)
        ws.pop("mvs").close(); clk.mark("mvs_closed")
"""),
'''
for old, new in (("REP = [\n", EXTRA),
                 ('e2e_session_r8d.py", spec="SPEC_R8c_home_return.md §7"', 'e2e_session_r8e.py", spec="SPEC_R8c_home_return.md §7.9"')):
    if s.count(old) != 1:
        raise SystemExit(f"e2e_session_r8d.py 找不到恰好一處：{old[:60]!r}")
    s = s.replace(old, new)
exec(compile(s, str(D), "exec"), {"__name__": "__main__", "__file__": str(D)})
