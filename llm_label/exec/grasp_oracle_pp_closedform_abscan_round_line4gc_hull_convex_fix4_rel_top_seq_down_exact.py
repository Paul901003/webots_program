#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down_exact.py — P-P：＝…_seq_down.py ＋ IK 只收精確解
（ik_exact.patch；使用者 2026-11-24）。★ 新檔。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down as PPD   # noqa: E402
import ik_exact as IKE                                                                              # noqa: E402

IKE.patch()

if __name__ == "__main__":
    sys.stdin = PPD.SEQ.TOP.REL.FIX4.BASEMOD.LA.OFF._Stdin(sys.stdin)
    PPD.SEQ.TOP.REL.FIX4.BASEMOD.LA.OFF.O17c.main()
