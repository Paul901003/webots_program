#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq.py — ＝..._fix4_rel_top.py（P-P、放開高度、只 θ90）＋ 候選固定順序、通過就停、不算面積
（grasp_lazy_seq.patch；SPEC_grasp_seq_no_area.md）。★ 新檔。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top as TOP   # noqa: E402
import grasp_lazy_seq as SEQ                                                             # noqa: E402

SEQ.patch()

if __name__ == "__main__":
    sys.stdin = TOP.REL.FIX4.BASEMOD.LA.OFF._Stdin(sys.stdin)
    TOP.REL.FIX4.BASEMOD.LA.OFF.O17c.main()
