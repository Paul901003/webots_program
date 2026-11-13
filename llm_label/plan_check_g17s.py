#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g17s.py — 分層抽題（stkb_strat）LLM 規劃用檢查器：規則同 plan_check_g17.py，兩處不同（plan_check_g17.py 不改）：
1. oracle＝exec/grasp_oracle_g17h_lazy_mm2_sgw.py（篩題用的同一套：g17h_lazy 夾取、面積取到 1 mm² 排序、場景圖 llm_label_sg_stkb_world）。
2. 放置回饋（使用者 2026-11-10「會碰撞就不是解」）：放置姿態的 IK 解若全部碰撞、且碰撞對象沒有任何物體（只有手臂本身／桌面，
   oracle 記 objs=["robot"]），回饋同無 IK 解："no IK solution exists for the placing pose"。原 place_feedback 此情況回 None → 只顯示 "(Failed)"
   （篩題 341 題中 2 次：stkb4_scene0216 O0→O3、stkb5_scene0194 O2→O4）。撞到物體 O_a、no_path、no_spot、no_ik 句子不變。
   套用方式：替換 plan_check_g17 模組的 place_feedback（step() 以模組全域名呼叫）；import 本模組即套用並斷言。
   替換後仍回 None（未知失敗型態）→ raise（不靜默顯示 "(Failed)"）。
"""
from pathlib import Path

import plan_check_g17 as _B
from plan_check_g17 import Oracle, check, load, step  # noqa: F401

ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle_g17h_lazy_mm2_sgw.py"
NO_IK_PLACE = "no IK solution exists for the placing pose"
_orig = _B.place_feedback


def place_feedback(r):
    fb = _orig(r)
    if fb is not None:
        return fb
    at = r.get("attempts", [])
    if at and all(a["gate"] == "collision" and not any(o.startswith("O") for o in a["objs"]) for a in at):
        return NO_IK_PLACE
    raise RuntimeError(f"放置失敗但無對應回饋：gate={r.get('gate')} attempts={at}")


_B.place_feedback = place_feedback
if _B.place_feedback is not place_feedback:
    raise RuntimeError("place_feedback 未替換")


class OracleProc(_B.PC.OracleProc):
    def __init__(self, oracle_path=ORACLE):
        super().__init__(oracle_path)
