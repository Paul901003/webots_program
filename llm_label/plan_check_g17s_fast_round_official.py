#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g17s_fast_round_official.py — oracle 換成 _round_official（IK 公式＝官方 UR5e 尺寸）；原說明：plan_check_g17s_fast_round_noref.py — oracle 換成 _round_noref（拿掉預備點精修）；其餘同 plan_check_g17s_fast_round.py。原說明：同 plan_check_g17s_fast_box3.py（規則、回饋句全部相同），oracle 換成
exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_round.py（圓角方塊歐式 3 cm、交接點 d 封閉式、RRT 起終點預檢、home_check；使用者 2026-11-15）。原檔不改。
"""
from pathlib import Path

import plan_check_g17s as _S
from plan_check_g17s import Oracle, check, load, step, place_feedback  # noqa: F401

ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle_g17h_lazy_mm2_sgw_fast_round_official.py"


class OracleProc(_S.OracleProc):
    def __init__(self, oracle_path=ORACLE):
        super().__init__(oracle_path)
