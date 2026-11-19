#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""on_rule_v5.py — on 規則 v5（使用者 2026-11-17 確認；TASK_SPEC.md §16.9）。只定義規則，流程＝on_flow.py（規則當參數傳入）。
規則：X 在 Y 上 ⟺
  (1) X 質心 z > Y 質心 z（質心＝佔據體素索引平均，各軸）；
  (2) X 質心的 xy 落在 Y 的 xy 投影內：格位 (floor(mean_i+0.5), floor(mean_j+0.5)) 處 Y.any(axis=2) 為真；
  (3) 垂直接觸：存在 X 的體素其正下方一格是 Y 的體素（同 on_rule_v4.vcontact）。
不設任何公分／格數／比例門檻。已知限制：Y 中空／環狀而 X 質心落在洞上會漏判。
用法：on_rule_v5.py --mode gt|pred --out NAME (<scene ...> | --all) → on_v2_runs/<out>.jsonl
"""
import numpy as np

import on_flow as F

RULE = "質心 z 較高 且 X 質心 xy 落在 Y 的 xy 投影內 且 X 有體素正下方一格為 Y 體素（on_rule_v5）"


def on_v5(occs, gm, vs):
    """回傳 [(X, Y, [ci, cj])]；[ci, cj]＝X 質心所在 xy 格位。"""
    cen = {k: np.array(np.nonzero(o)).mean(axis=1) for k, o in occs.items()}
    fp = {k: o.any(axis=2) for k, o in occs.items()}
    out = []
    for x, ox in occs.items():
        ci, cj = int(np.floor(cen[x][0] + 0.5)), int(np.floor(cen[x][1] + 0.5))
        for y, oy in occs.items():
            if x == y or not cen[x][2] > cen[y][2] or not fp[y][ci, cj]:
                continue
            if (ox[:, :, 1:] & oy[:, :, :-1]).any():
                out.append((x, y, [ci, cj]))
    return out


if __name__ == "__main__":
    F.main(on_fn=on_v5, rule_text=RULE, script=__file__)
