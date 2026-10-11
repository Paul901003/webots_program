# 每視角場景圖（左右/前後改世界 xy 水平方向）— 2026-10-11

## 目的
任務規劃的輸入場景圖：`on` 全局；`blocks_access`、左右、前後每視角一份（使用者定案，不做上下）。

## 定義（使用者定案：只看相機→物體的 xy 方向，不轉相機座標軸）
每視角 V、有序對 (A,B)，只用世界 xy：
- u = normalize(mid_xy − cam_xy)，mid_xy = A、B 質心 xy 中點；r = (u_y, −u_x)；d = A.xy − B.xy
- d·u > 0.03 m → A 在 B 後；< −0.03 → 前；d·r > 0.03 → A 在 B 右；< −0.03 → 左；死區內不產生關係
- |mid_xy − cam_xy| < 0.01 m → raise（方向無定義）
- 質心：`eval_mesh.solid_mesh_occ(use_cache=False)` 實心佔據體素中心平均（網格取 `srp_hull_mv2_v12_am1` hull.npz；>50 voxel）
- 相機位置：`actual/annotations.json` 的 `camera_pos_m`（只用 xy）

### 為何棄用舊版（相機座標 x/z）
舊版 d = R_w2c (cen_A − cen_B)，前後取相機深度 z。實測 stkb3_scene0001 的 sugar_box（疊在 pudding_box 上，
質心 z 0.1243 vs 0.0198，xy 幾乎相同）12 視角全判「前」：相機俯視，深度軸含垂直分量。舊輸出已刪（使用者同意）。

## 執行
`llm_label/build_perview_sg.py nb3_scene0001 occb3_scene0001 stkb3_scene0001`
→ `data/eval/llm_label_sg_perview/<scene>/{scene_graph.json(含 build_meta), scene_graph.txt}`

## 結果
終端輸出：
```
nb3_scene0001: nodes=3 on=0 cam→mid min hdist=0.0837 m
occb3_scene0001: nodes=3 on=0 cam→mid min hdist=0.0891 m
stkb3_scene0001: nodes=3 on=1 cam→mid min hdist=0.1308 m
```
檢查（分母：每場 6 有序對 × 12 視角 = 72，左右、前後各一）：
- 反對稱違反（M[A][B] 與 M[B][A] 不互為相反）：三場 0
- stkb3 堆疊對（sugar_box on pudding_box）：12 視角左右、前後全為「無」（d·u ∈ [−0.0012, −0.0007] m，|d·r| ≤ 0.0010 m）
- 與舊版（相機座標）不同的格數（改版前試算，72 格中）：

| 場景 | 前後不同 | 左右不同 |
|---|---|---|
| nb3_scene0001 | 6 | 14 |
| occb3_scene0001 | 22 | 8 |
| stkb3_scene0001 | 36 | 8 |

- 目視：stkb3 view_el30_az135（cups 右、後）、view_el30_az195（cups 右、前）與 `actual/images` 一致。

## 範圍/限制
- 只跑 3 場；排除項：無（GEX 物體若在場景中照常建節點，這 3 場無 GEX）。
- 執行時 trimesh `grouping.py` 印 RuntimeWarning（invalid value encountered in cast），來自 solid_mesh_occ 載 mesh；未影響物體數斷言（>50 voxel 物體 == objects_full）。成因未查【待驗證】。
