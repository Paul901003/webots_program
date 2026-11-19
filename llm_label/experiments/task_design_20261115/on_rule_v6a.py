#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""on_rule_v6a.py — on_rule_v6 的 (1)–(3)，不做多重支撐篩選（供與 v6 分開比較）。說明見 on_rule_v6.py。"""
import on_flow as F
import on_rule_v5_solid as S5
import on_rule_v6 as R6

if __name__ == "__main__":
    F.main(on_fn=R6.on_v6a, rule_text=R6.RULE_A, script=__file__, pred_prep=S5.fill, prep_text=S5.PREP)
