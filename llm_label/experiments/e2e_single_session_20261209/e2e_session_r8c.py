#!/usr/bin/env python3
"""e2e_session_r8c.py — R8c（SPEC_R8c_home_return.md §1.3）。★ 新檔（2026-12-16）。e2e_session_r8b.py 不改。
＝ e2e_session_r8b.py 原樣 exec，原始碼在記憶體內換兩處（各斷言恰好一次）：
  1. 規劃 wrap：wrap/w_plan_pp_r8.py → wrap/w_plan_pp_r8c.py（起點＝拍照 HOME、每個可執行計畫多算回家路徑 check_o.home）。
  2. session_meta 的 script／spec 換成本檔／SPEC_R8c。
REAL_HOME_DEG 必須已在環境變數（run_session_r8c.sh 設；r8b 的 base_env 會整份帶給規劃子程序 → oracle）。"""
import json, os
from pathlib import Path
if len(json.loads(os.environ["REAL_HOME_DEG"])) != 6:
    raise SystemExit("REAL_HOME_DEG 需 6 個角度")
W = Path(__file__).resolve().parent / "e2e_session_r8b.py"
s = W.read_text()
for old, new in (('str(HERE / "wrap/w_plan_pp_r8.py")', 'str(HERE / "wrap/w_plan_pp_r8c.py")'),
                 ('M = dict(script="llm_label/experiments/e2e_single_session_20261209/e2e_session_r8b.py", spec="SPEC_R8b_overlap_timeline.md",',
                  'M = dict(script="llm_label/experiments/e2e_single_session_20261209/e2e_session_r8c.py", spec="SPEC_R8c_home_return.md", real_home_deg=json.loads(os.environ["REAL_HOME_DEG"]),')):
    if s.count(old) != 1:
        raise SystemExit(f"e2e_session_r8b.py 找不到恰好一處：{old}")
    s = s.replace(old, new)
exec(compile(s, str(W), "exec"), {"__name__": "__main__", "__file__": str(W)})
