#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_bscan.py — ＝grasp_oracle_pp_closedform.py，唯一差別：B 改逐格（grasp_closedform_approach.B_MODE="scan"，
後退每 1 mm 用 fcl 查一次 70 個合爪凸塊對支撐物/桌 5 mm、其他物體 3 cm；使用者 2026-11-20「是」：比照 MoveIt 路徑檢查）。★ 新檔。
環境變數 B_COMPARE=1：另算原精確 B 只記錄（timing 的 d_b_exact、t_B_exact），並斷言逐格答案 ≥ 精確答案、且不落在精確禁止區間內。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform as OC     # noqa: E402

OC.CFA.B_MODE = "scan"
OC.CFA.B_COMPARE = os.environ.get("B_COMPARE") == "1"
if OC.CFA.E_MODE != "fast" or OC.CFA.G_MODE != "fast" or OC.CFA.SCAN_STEP != 0.001:
    raise RuntimeError("設定不符")

if __name__ == "__main__":
    sys.stdin = OC.LA.OFF._Stdin(sys.stdin)
    OC.LA.OFF.O17c.main()
