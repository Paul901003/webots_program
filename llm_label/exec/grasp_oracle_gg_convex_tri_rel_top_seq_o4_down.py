#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_gg_convex_tri_rel_top_seq_o4_down.py — 出題／G-G oracle：＝grasp_oracle_gg_convex_tri_rel_top_seq.py ＋ grasp_gg_o4.patch()
（目標 GT 網格 0／支撐物・目的物外框方塊 ⊕ 5 mm／其他外框方塊 ⊕ 3 cm／預備點全部 ⊕ 3 cm）＋ MoveIt＝faithful_v6_gg.Server
（MoveIt 各段形狀與幾何檢查相同、夾著的物體 GT 網格、夾著的 RRT 夾爪朝下 0.1 rad）。使用者 2026-11-24。★ 新檔。
（取代 …_o3_down.py：該檔未用於任何結果。）"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_gg_convex_tri_rel_top_seq as SEQ   # noqa: E402
import grasp_gg_o4 as O4                               # noqa: E402
import faithful_v2 as F2                               # noqa: E402
import faithful_v5_hull_fix as F5X                     # noqa: E402
import faithful_v6_gg as F6                            # noqa: E402

if "grasp_gg_o3" in sys.modules:
    raise RuntimeError("grasp_gg_o3 已載入，不可與 o4 混用")
O4.patch()
if F2.Server is not F5X.Server:
    raise RuntimeError("F2.Server 不是 v5_hull_fix")
F2.Server = F6.Server

if __name__ == "__main__":
    sys.stdin = SEQ.TOP.REL.GT.LA.OFF._Stdin(sys.stdin)
    SEQ.TOP.REL.GT.LA.OFF.O17c.main()
