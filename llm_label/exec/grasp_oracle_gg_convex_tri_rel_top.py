#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_gg_convex_tri_rel_top.py — ＝grasp_oracle_gg_convex_tri_rel.py（G-G、放開高度新規則）＋ 夾取只留 θ90
（grasp_top_only.patch；SPEC_grasp_top_only.md）。★ 新檔。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_gg_convex_tri_rel as REL   # noqa: E402  (import 即套用放開高度)
import grasp_top_only as TOP                   # noqa: E402

TOP.patch()

if __name__ == "__main__":
    sys.stdin = REL.GT.LA.OFF._Stdin(sys.stdin)
    REL.GT.LA.OFF.O17c.main()
