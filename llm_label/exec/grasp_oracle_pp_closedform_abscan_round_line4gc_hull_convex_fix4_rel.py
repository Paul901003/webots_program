#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel.py — ＝..._fix4.py（P-P 方塊 v4 修正）＋ 放開高度新規則
（grasp_place_release.patch；SPEC_place_release_height.md）。★ 新檔。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4 as FIX4   # noqa: E402
import grasp_place_release as PR   # noqa: E402

PR.patch()

if __name__ == "__main__":
    sys.stdin = FIX4.BASEMOD.LA.OFF._Stdin(sys.stdin)
    FIX4.BASEMOD.LA.OFF.O17c.main()
