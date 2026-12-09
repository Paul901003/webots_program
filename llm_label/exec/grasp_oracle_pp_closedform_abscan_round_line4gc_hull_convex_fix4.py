#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4.py — ＝..._hull_convex_fix3.py，深度搜尋換成 grasp_convex_grasp_v4
（「無解」只在推到 d_far 時才判；擦邊記單點）。★ 新檔（使用者 2026-11-23「是」：查 P-P 540 題有沒有受 v3 誤判無解影響）；舊入口不改。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex as BASEMOD   # noqa: E402
import grasp_convex_grasp_v4 as CG4   # noqa: E402
import faithful_v2 as F2              # noqa: E402
import faithful_v5_hull as F5H        # noqa: E402
import faithful_v5_hull_fix as F5X    # noqa: E402

if F2.Server is not F5H.Server:
    raise RuntimeError("替換前 F2.Server 不是 v5 hull")
F2.Server = F5X.Server
BASEMOD.CG = CG4
if BASEMOD.geometry_convex.__globals__["CG"] is not CG4:
    raise RuntimeError("CG 替換失敗")

if __name__ == "__main__":
    sys.stdin = BASEMOD.LA.OFF._Stdin(sys.stdin)
    BASEMOD.LA.OFF.O17c.main()
