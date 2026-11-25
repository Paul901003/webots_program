#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down_exact_v5.py — P-P：＝…_seq_down_exact.py，
只把 P-P 場景來源模組換成 grasp_oracle_pp_v5（接受 pp_scene_graph_v5／pp_shapes_v5 產的 29 個新場景）。
做法同 grasp_oracle_gg_convex_tri：在 P-P 鏈 import 前註冊 sys.modules["grasp_oracle_pp"]。★ 新檔。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if "grasp_oracle_pp" in sys.modules:
    raise RuntimeError("grasp_oracle_pp 已載入")
import grasp_oracle_pp_v5 as PPV5   # noqa: E402
sys.modules["grasp_oracle_pp"] = PPV5
import grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down_exact as DEX   # noqa: E402
import grasp_oracle_pp_lazyapproach as LA   # noqa: E402

if LA.PP is not PPV5:
    raise RuntimeError("P-P 鏈沒有接到 grasp_oracle_pp_v5")

if __name__ == "__main__":
    sys.stdin = DEX.PPD.SEQ.TOP.REL.FIX4.BASEMOD.LA.OFF._Stdin(sys.stdin)
    DEX.PPD.SEQ.TOP.REL.FIX4.BASEMOD.LA.OFF.O17c.main()
