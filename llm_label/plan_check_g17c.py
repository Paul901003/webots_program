#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g17c.py — g17c 檢查器：規則與 plan_check_g17.py 完全相同（直接沿用其 step/check/load），只換 oracle 為
exec/grasp_oracle_g17c.py（使用者 2026-11-08：place(X, table) 放到工作空間外、手臂可達的放置區 6 格（逐格完整運動檢查）；沿用 g17b IK 種子修正）。
放置區 6 格皆不通過時回饋 "no free spot on the table"。plan_check_g17.py 不改。
"""
from pathlib import Path

import plan_check_g17 as _B
from plan_check_g17 import Oracle, check, load, place_feedback, step  # noqa: F401

ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle_g17c.py"


class OracleProc(_B.PC.OracleProc):
    def __init__(self, oracle_path=ORACLE):
        super().__init__(oracle_path)
