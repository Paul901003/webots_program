#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_gg_convex_tri_rel.py — ＝grasp_oracle_gg_convex_tri.py ＋ 放開高度新規則（grasp_place_release.patch；SPEC_place_release_height.md）。★ 新檔。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_gg_convex_tri as GT   # noqa: E402
import grasp_place_release as PR          # noqa: E402

PR.patch()

if __name__ == "__main__":
    sys.stdin = GT.LA.OFF._Stdin(sys.stdin)
    GT.LA.OFF.O17c.main()
