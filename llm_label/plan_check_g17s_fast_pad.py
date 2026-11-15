#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g17s_fast_pad.py — 同 plan_check_g17s_fast.py（規則、回饋句全部相同），只把 oracle 換成
exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_pad.py（MoveIt 依段落切換 3 cm padding；使用者 2026-11-14）。plan_check_g17s_fast.py 不改。
"""
from pathlib import Path

import plan_check_g17s as _S
from plan_check_g17s import Oracle, check, load, step, place_feedback  # noqa: F401

ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle_g17h_lazy_mm2_sgw_fast_pad.py"


class OracleProc(_S.OracleProc):
    def __init__(self, oracle_path=ORACLE):
        super().__init__(oracle_path)
