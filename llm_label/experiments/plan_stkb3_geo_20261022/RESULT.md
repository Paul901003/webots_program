# 規劃層：按需幾何驗證（規格二修訂版）— 2026-10-22

使用者確認：第一輪只給節點與 ontop_of；檢查器遇到 pick(X) 才呼叫 MoveIt grasp oracle（grasp_gen_v3 --closing-allow-target 規則，
場景 = 在場物體）；目標只剩自己仍不可夾 → 「無法完成規劃」；place 後物體自場景移除（限制）。
程式：`llm_label/exec/grasp_oracle.py`、`llm_label/plan_check_geo.py`、`llm_label/plan_llava_geo.py`。MoveIt：domain 58 Bullet camfix。

## 檢查器自我測試（stkb3_scene0001，`plan_check_geo.py`）
9 個案例全部符合預期（clear 違規不呼叫 oracle；gripper_empty、in_gripper、done 位置、未拿目標、非法動作、非 JSON）。

| 目標 | 無解 | BFS 最短計畫 | oracle 呼叫 | MoveIt 檢查 |
|---|---|---|---|---|
| O0 布丁盒 | 否 | pick(O1) → place(O1) → pick(O0) → done | 6 | 470 |
| O1 糖盒 | 否 | pick(O1) → done | 3 | 207 |
| O2 杯子 | 否 | pick(O2) → done | 3 | 330 |

O1 移走後（在場 O0、O2），oracle 判 O0 可夾。

## 範例場景（沿用基準 0021 / 0022）無法產生範例
`plan_llava_geo.py` 在範例 1 停止：stkb3_scene0021 O0 BFS 無解。逐物體診斷：

| 場景 | 物體 | 在場 | 結果 | 原因（數據） |
|---|---|---|---|---|
| 0021 | O0 036_wood_block（被 O1 壓） | 只有 O0 | 可夾（short θ75） | — |
| 0021 | O1 007_tuna_fish_can（z 0.206–0.240，在 O0 上） | 只有 O1 | 可夾（short θ60） | — |
| 0021 | O1 | 全部 | 不可夾，blockers=[O0] | 有 IK 的 5 個候選全在**合爪過程指墊 ↔ O0（支撐物）**；其餘 9 個無 IK |
| 0021 | O2 048_hammer | 只有 O2 | 無候選 | 水平 OBB 0.126 / 0.336 > MAX_W 0.12，候選略過 |
| 0022 | O0 071_nine_hole_peg_test | 只有 O0 | 無候選 | 0.131 / 0.152 > MAX_W |
| 0022 | O1 065-j_cups（寬 0.103，在 O0 上） | 只有 O1 | 不可夾 | 有 IK 的候選全在下探時內指節 ↔ O1 |
| 0022 | O2 029_plate | 只有 O2 | 無候選 | 0.26 > MAX_W |

- 上抬規則（grasp_gen_v3）只在「合爪過程夾爪碰**桌面**」時上抬夾取點；碰到支撐物體不上抬 → 0021 O1 被支撐物擋死。
- 候選只用整體水平 OBB 寬度判斷（槌子柄、盤緣等局部可夾處不在候選內），為候選產生規則的限制。

## 規則追加：合爪碰支撐物也上抬（使用者 2026-10-22「要」）
`grasp_gen_v3.py --closing-raise-support`；`grasp_oracle.py` 固定開啟。重算 stkb3_scene0021（move_group 重啟後，domain 58 Bullet）：

| oracle 呼叫 | 在場 | 結果 |
|---|---|---|
| O1 鮪魚罐 | O0、O1、O2 | **可夾**（short θ60，夾取點上抬 δ 0.035），MoveIt 檢查 251 |
| O0 木塊 | O0、O2（O1 已放下） | 可夾（short θ75） |
| O2 槌子 | 只有 O2 | 無候選（寬度 > MAX_W）→ 無法完成規劃 |

→ 範例 1（0021，目標 O0）BFS：pick(O1) → place(O1) → pick(O0) → done。
範例 2（0022）仍無可用目標：三物體皆不可夾（兩個超寬、杯子下探時內指節碰杯），與本規則無關。
