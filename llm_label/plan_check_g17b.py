#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g17b.py — g17b 檢查器：規則與 plan_check_g17.py 完全相同（直接沿用其 step/check/load），只換 oracle 為
exec/grasp_oracle_g17b.py（使用者 2026-11-08：place(X, table) 不找空位、直接移到場外固定格並一律成功；另修 IK 種子超出範圍）。
因此 "no free spot on the table" 回饋不會再出現。plan_check_g17.py 不改。
"""
from pathlib import Path

import plan_check_g17 as _B
from plan_check_g17 import Oracle, check, load, place_feedback, step  # noqa: F401

ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle_g17b.py"


class OracleProc(_B.PC.OracleProc):
    def __init__(self, oracle_path=ORACLE):
        super().__init__(oracle_path)
