#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g17s_fast.py — 同 plan_check_g17s.py（規則、回饋句、place_feedback 替換全部相同），只把 oracle 換成加速版
exec/grasp_oracle_g17h_lazy_mm2_sgw_fast.py（解析 IK＋sweep_t 寫法；使用者 2026-11-11「加速版接上」；plan_check_g17s.py 不改）。
加速版驗證：llm_label/experiments/sayplan_nl_20261111/check_ik_fast.py、check_sweep_fast.py、check_oracle_fast.py、check_oracle_repeat.py
（T2 341 筆參考解：可行判定 341/341 相同；回饋 340/341 相同，#314 解析 IK 找到數值 IK 漏的夾法）。
"""
from pathlib import Path

import plan_check_g17s as _S
from plan_check_g17s import Oracle, check, load, step, place_feedback  # noqa: F401

ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle_g17h_lazy_mm2_sgw_fast.py"


class OracleProc(_S.OracleProc):
    def __init__(self, oracle_path=ORACLE):
        super().__init__(oracle_path)
