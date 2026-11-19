#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""on_rule_v5_layer.py — 預測端：實例表面標籤「逐層」填實心，再套 on_rule_v5.on_v5（使用者 2026-11-17 確認試作）。
緣由：on_rule_v5_solid.py（三維最近表面）全量 4898 場漏判 210 條中 45 條為：上方物體質心正下方整柱被填成上方物體自己
  （下方物體被蓋住的頂面無標籤，內部格子離上方物體表面較近），下方物體的投影成甜甜圈、質心落在洞裡。
填法：每個 z 層各自做——該層 hull 佔據內的無標籤體素繼承「同一層內」最近（二維歐氏距離）有標籤體素的標籤。
  某層有佔據但完全沒有標籤時，該層退回三維最近（on_rule_v5_solid.fill 的結果），層數記在 N_FALLBACK。只在記憶體做，不寫實例目錄。
規則本身＝on_rule_v5.on_v5，不變。用法：on_rule_v5_layer.py --mode pred --out NAME (<scene ...> | --all) → on_v2_runs/<out>.jsonl
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

import on_flow as F
import on_rule_v5 as R5
import on_rule_v5_solid as S5

PREP = "表面標籤逐層填實心：每個 z 層內無標籤體素繼承同層最近有標籤體素；整層無標籤則退回三維最近"
N_FALLBACK = [0, 0]               # [退回的層數, 有佔據的層數]


def fill_layer(lab, occ):
    if not (lab > 0).any():
        return lab
    out = np.zeros_like(lab); fb = None
    for k in range(lab.shape[2]):
        o = occ[:, :, k]
        if not o.any():
            continue
        N_FALLBACK[1] += 1
        l = lab[:, :, k]
        if (l > 0).any():
            _, inds = distance_transform_edt(l == 0, return_indices=True)
            f = l[tuple(inds)]
        else:
            if fb is None:
                fb = S5.fill(lab, occ)
            f = fb[:, :, k]; N_FALLBACK[0] += 1
        out[:, :, k] = np.where(o, f, 0)
    if not ((out > 0) == occ).all() or (out[lab > 0] != lab[lab > 0]).any():
        raise RuntimeError("逐層填實心後與 hull 佔據不符或改動了原表面標籤")
    return out


if __name__ == "__main__":
    F.main(on_fn=R5.on_v5, rule_text=R5.RULE, script=__file__, pred_prep=fill_layer, prep_text=PREP)
    print(f"fallback 層數 {N_FALLBACK[0]} / 有佔據層數 {N_FALLBACK[1]}", flush=True)
