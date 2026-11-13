#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g17h.py — g17h 檢查器：規則與 plan_check_g17.py 完全相同（沿用其 step/check/load），只換 oracle 為
exec/grasp_oracle_g17h.py（＝g17c 放置區＋IK 種子修正，再加使用者 2026-11-09 夾取：g17f 夾取＋候選依 θ 由正上方往斜排序（θ90→75→60→45，同 θ 依面積），見 exec/grasp_g17h.py）。
plan_check_g17.py / g17c / g17d 不改。
"""
from pathlib import Path

import plan_check_g17 as _B
from plan_check_g17 import Oracle, check, load, place_feedback, step  # noqa: F401

ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle_g17h.py"


class OracleProc(_B.PC.OracleProc):
    def __init__(self, oracle_path=ORACLE):
        super().__init__(oracle_path)
