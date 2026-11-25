#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down.py — ＝..._fix4_rel_top_seq.py（P-P）＋ 夾著東西時夾爪朝下
（MoveIt 客戶端 faithful_v5_round_down.ServerHull；SPEC_carry_gripper_down.md；使用者 2026-11-24「PP當然要夾爪向下」）。★ 新檔。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq as SEQ   # noqa: E402
import faithful_v2 as F2                                  # noqa: E402
import faithful_v5_hull_fix as F5X                        # noqa: E402
import faithful_v5_round_down as F5D                      # noqa: E402

if F2.Server is not F5X.Server:
    raise RuntimeError("F2.Server 不是 v5_hull_fix")
F2.Server = F5D.ServerHull

if __name__ == "__main__":
    sys.stdin = SEQ.TOP.REL.FIX4.BASEMOD.LA.OFF._Stdin(sys.stdin)
    SEQ.TOP.REL.FIX4.BASEMOD.LA.OFF.O17c.main()
