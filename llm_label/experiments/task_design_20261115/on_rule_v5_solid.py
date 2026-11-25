#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""on_rule_v5_solid.py — 預測端：實例表面標籤先填實心，再套 on_rule_v5.on_v5（使用者 2026-11-17 確認試作）。
緣由：v5 直接用在預測實例 12 場子集 TP 0／12（兩端都找到者）：實例只有 hull 表面有標籤，被上方物體蓋住的內部無標籤，
  下方物體的 xy 投影在上方物體質心處是洞（on_v2_runs/v5_pred_subset12.jsonl）。
填實心：抄 srp/stage2_instances/fill_solid.py fill() 的三行（2026-11-17 版）：hull 佔據內每個無標籤體素繼承最近（歐氏距離）有標籤體素的標籤。
  只在記憶體做，不寫實例目錄；fill_solid.py 不改。GT 端（--mode gt）不受影響（GT 本來就是實心）。
用法：on_rule_v5_solid.py --mode pred --out NAME (<scene ...> | --all) → on_v2_runs/<out>.jsonl
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

import on_flow as F
import on_rule_v5 as R5

PREP = "表面標籤填實心：hull 佔據內無標籤體素繼承最近有標籤體素（同 fill_solid.fill）"


def fill(lab, occ):
    if not (lab > 0).any():
        return lab
    _, inds = distance_transform_edt(lab == 0, return_indices=True)
    out = lab[tuple(inds)].copy(); out[~occ] = 0
    if not ((out > 0) == occ).all() or (out[lab > 0] != lab[lab > 0]).any():
        raise RuntimeError("填實心後與 hull 佔據不符或改動了原表面標籤")
    return out


if __name__ == "__main__":
    F.main(on_fn=R5.on_v5, rule_text=R5.RULE, script=__file__, pred_prep=fill, prep_text=PREP)
