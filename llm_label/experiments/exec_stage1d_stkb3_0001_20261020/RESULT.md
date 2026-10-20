# 執行第 1 階段第四版（夾短邊、接近方向轉到 ⟂ 短邊、夾取深度 = 指墊半長）— 2026-10-20

背景：Webots 執行 stage1b 軌跡（`controllers/llm_label_traj_viewer`，使用者目視）：夾取方向錯、夾爪不夠開、沒夾到。
數據（只印）：O1 sugar_box 短邊 0.048 m 方向正確，但依舊規則（短邊投影到 ⟂ 視線平面）閉合方向與短邊夾角餘弦 0.635，
物體沿閉合方向寬 0.143 m > Robotiq 2F-140 開口 0.14 m。使用者選 (C)：接近方向轉到 ⟂ 短邊、閉合 = 短邊；夾取深度改為指墊後緣貼表面。

指令：`llm_label/exec/stage1d_shortside.py stkb3_scene0001 0`（planning bridge 已啟動）→ `.../O0/stage1d.json`；all_ok = false，未產生軌跡。

## 結果
- pick(O1, view_el30_az135)：u_C 偏轉 50.6°，接近 (−0.03, −0.89, −0.46)，夾取深度 0.035 m，沿閉合方向寬 0.048 m；
  δ = 0～0.070 m 全部 0 組 IK 解。
- 診斷（只印）：(C) 規則下 O1 在 12 個視角（偏轉 13.8°～69.2°）、200 種子 × 兩閉合軸正負號：IK 解全部 0。

## 可達距離（只印）
| 項目 | 離肩關節 (−0.4, 0, 0.163) 距離 |
|---|---|
| O0 pudding_box 質心 | 水平 0.881 m |
| O1 sugar_box 質心 | 水平 0.880 m |
| O2 cups 質心 | 水平 0.819 m |
| stage1b 可達的 pick(O1) 預備點 toolSlot | 0.688 m |
| stage1b 可達的 place(O1) 預備點 toolSlot | 0.315 m |
| stage1b 可達的 pick(O0) 預備點 toolSlot | 0.697 m |
| stage1d 無解：正上方接近 toolSlot | 0.928 m |
| stage1d 無解：view_el30_az135 偏轉後 toolSlot | 0.927 m |
| 20000 組隨機關節角 toolSlot 最遠 | 0.969 m |

## 事實
- 物體質心離肩水平 0.82–0.88 m，在手臂可達範圍邊緣。O1 短邊方向 ≈ 世界 x（−1.0, 0.03, 0）＝ 指向/背離手臂，
  與短邊垂直的接近方向不能從手臂側伸過來，toolSlot 需到 0.93 m，12 個視角皆無 IK 解。
- stage1b 可達的姿態都是從手臂側往外接近（toolSlot 0.69–0.70 m）。
