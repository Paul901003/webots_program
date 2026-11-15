#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g17s_fast_box3.py — 同 plan_check_g17s_fast_box2.py，oracle 換成 box3（每題開始 reset 清掉跨題 FK 記錄，固定格點啟動時算好；使用者 2026-11-14）。以下為原說明：同 plan_check_g17s_fast_box.py，oracle 換成 box2（夾取預備點距離由 3 cm 安全距離推得；使用者 2026-11-14）。以下為原說明：同 plan_check_g17s_fast.py（規則、回饋句全部相同），只把 oracle 換成
exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_box3.py（MoveIt 場景物體改方塊、依段落放大 3 cm（faithful_v4_box）；使用者 2026-11-14）。plan_check_g17s_fast.py 不改。
"""
from pathlib import Path

import plan_check_g17s as _S
from plan_check_g17s import Oracle, check, load, step, place_feedback  # noqa: F401

ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle_g17h_lazy_mm2_sgw_fast_box3.py"


class OracleProc(_S.OracleProc):
    def __init__(self, oracle_path=ORACLE):
        super().__init__(oracle_path)
