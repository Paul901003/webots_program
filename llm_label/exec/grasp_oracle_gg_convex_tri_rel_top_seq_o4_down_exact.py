#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_gg_convex_tri_rel_top_seq_o4_down_exact.py — 出題／G-G：＝…_o4_down.py ＋ IK 只收精確解（ik_exact.patch；
使用者 2026-11-24「這種一定要有姿態存在的不能是近似解」）。★ 新檔。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_gg_convex_tri_rel_top_seq_o4_down as O4D   # noqa: E402
import ik_exact as IKE                                         # noqa: E402

IKE.patch()

if __name__ == "__main__":
    sys.stdin = O4D.SEQ.TOP.REL.GT.LA.OFF._Stdin(sys.stdin)
    O4D.SEQ.TOP.REL.GT.LA.OFF.O17c.main()
