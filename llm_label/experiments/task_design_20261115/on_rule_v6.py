#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""on_rule_v6.py — on 規則 v6（使用者 2026-11-17 確認試作）：v5 的條件 (2) 與多重支撐處理改參照 SceneVerse。流程＝on_flow.py（規則當參數傳入）。
規則：X 在 Y 上 ⟺
  (1) X 質心 z > Y 質心 z（同 v5）；
  (2) X 質心的 xy 格位落在 Y 的軸對齊外框內（Y 佔據體素在 x、y 的最小～最大索引，含端點）
      ← SceneVerse preprocess/ssg/relationships/support.py 第 34–37 行 "must be centered"（物體中心在支撐物底面矩形內；矩形＝中心±尺寸/2，ObjNode.py 第 23–37 行）；
  (3) X 有體素正下方一格是 Y 的體素（同 v5；不採 SceneVerse 的 20%／80% 高度比例與第 27 行）；
  (4) keep_highest=True 時：同一個 X 有多個 Y 滿足 (1)–(3) 只留質心 z 最高的 Y
      ← support.py 第 50–61 行 optimaze_support_loops（留 position[2] 最高者；此處 position 換成質心）。
不採用 SceneVerse「支撐物底面積須較大」（第 17 行，與本資料集堆疊設計衝突）。無公分／比例門檻。
本檔＝(1)–(4) 全開；on_rule_v6a.py＝只開 (1)–(3)，供分開比較。預測端同 v5：先 on_rule_v5_solid.fill 填實心。
用法：on_rule_v6.py --mode gt|pred --out NAME (<scene ...> | --all) → on_v2_runs/<out>.jsonl
"""
import numpy as np

import on_flow as F
import on_rule_v5_solid as S5

RULE = "質心 z 較高 且 X 質心 xy 落在 Y 的軸對齊外框內 且 X 有體素正下方一格為 Y 體素；多個 Y 留質心最高者（on_rule_v6）"
RULE_A = "質心 z 較高 且 X 質心 xy 落在 Y 的軸對齊外框內 且 X 有體素正下方一格為 Y 體素（on_rule_v6a，不做多重支撐篩選）"


def on_v6(occs, gm, vs, keep_highest=True):
    """回傳 [(X, Y, [ci, cj])]。"""
    cen, box = {}, {}
    for k, o in occs.items():
        idx = np.array(np.nonzero(o)); cen[k] = idx.mean(axis=1)
        box[k] = (idx[0].min(), idx[0].max(), idx[1].min(), idx[1].max())
    out = []
    for x, ox in occs.items():
        ci, cj = int(np.floor(cen[x][0] + 0.5)), int(np.floor(cen[x][1] + 0.5))
        ys = []
        for y, oy in occs.items():
            if x == y or not cen[x][2] > cen[y][2]:
                continue
            i0, i1, j0, j1 = box[y]
            if not (i0 <= ci <= i1 and j0 <= cj <= j1):
                continue
            if (ox[:, :, 1:] & oy[:, :, :-1]).any():
                ys.append(y)
        if keep_highest and len(ys) > 1:
            ys = [max(ys, key=lambda y: cen[y][2])]
        out += [(x, y, [ci, cj]) for y in ys]
    return out


def on_v6a(occs, gm, vs):
    return on_v6(occs, gm, vs, keep_highest=False)


if __name__ == "__main__":
    F.main(on_fn=on_v6, rule_text=RULE, script=__file__, pred_prep=S5.fill, prep_text=S5.PREP)
