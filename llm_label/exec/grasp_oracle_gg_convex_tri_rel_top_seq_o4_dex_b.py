#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_gg_convex_tri_rel_top_seq_o4_dex_b.py — 出題／G-G：＝…_o4_down_exact.py，MoveIt 客戶端換 faithful_v7_gg.Server
（直線段夾著的物體對其他物體間距 0、夾爪／手臂仍 3 cm；使用者 2026-11-24 選 (b)）。★ 新檔。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_gg_convex_tri_rel_top_seq_o4_down_exact as DEX   # noqa: E402
import faithful_v2 as F2                                              # noqa: E402
import faithful_v6_gg as F6                                           # noqa: E402
import faithful_v7_gg as F7                                           # noqa: E402

if F2.Server is not F6.Server:
    raise RuntimeError("F2.Server 不是 faithful_v6_gg.Server")
F2.Server = F7.Server

if __name__ == "__main__":
    sys.stdin = DEX.O4D.SEQ.TOP.REL.GT.LA.OFF._Stdin(sys.stdin)
    DEX.O4D.SEQ.TOP.REL.GT.LA.OFF.O17c.main()
