#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan.py — ＝grasp_oracle_pp_closedform_bscan.py（B 逐格），另把 A 改逐格（grasp_closedform_approach.A_MODE="scan"：
全開夾爪從 30 cm 往內推，fcl.distance 餘裕 ≥ 1 mm 時直接推進餘裕量、否則每 1 mm；使用者 2026-11-20「是」）。★ 新檔。
環境變數 A_COMPARE=1：另算原精確 A 只記錄（timing 的 d_c_exact、t_A_exact），並斷言關卡相同、逐格 d_c ≥ 精確且差 ≤ 1 mm＋EPS。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_bscan as OB_     # noqa: E402  (B_MODE="scan")

CFA = OB_.OC.CFA
CFA.A_MODE = "scan"
CFA.A_COMPARE = os.environ.get("A_COMPARE") == "1"
if CFA.B_MODE != "scan" or CFA.E_MODE != "fast" or CFA.G_MODE != "fast" or CFA.SCAN_STEP != 0.001:
    raise RuntimeError("設定不符")

if __name__ == "__main__":
    sys.stdin = OB_.OC.LA.OFF._Stdin(sys.stdin)
    OB_.OC.LA.OFF.O17c.main()
