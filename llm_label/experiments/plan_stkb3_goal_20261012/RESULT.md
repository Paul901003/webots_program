# 規劃 prompt 加目標狀態句（stkb3 前 20 場）— 2026-10-12

## 設定
與 `experiments/plan_stkb3_20261011` 完全相同，唯一變因：任務句後加
` The task is done when O<i> is held in the gripper.`（`plan_llava.py --goal`；build_meta.goal_sentence=true）。
指令：`llm_label/plan_llava.py --goal --out-root llm_label_plan_stkb3_goal stkb3_scene0001 … stkb3_scene0020`
輸出：`data/eval/llm_label_plan_stkb3_goal/<scene>/plans.json`。第 1 輪 prompt 891→905 tokens（scene0001 O0）。

## 結果（`llm_label/summarize_plans.py --root …`）
分母 60 題（20 場 × 3 節點），排除項：無（無 GEX）。層定義同前一份 RESULT。

| 版本 | 層 | 題數 | 一次可行 | 一次可行 % | 6 次內可行 | 6 次內可行 % | 平均生成次數 | 長度差分布 |
|---|---|---|---|---|---|---|---|---|
| 無目標句 | under | 20 | 0 | 0.0 | 11 | 55.0 | 5.05 | {4: 11} |
| 無目標句 | partial | 5 | 0 | 0.0 | 0 | 0.0 | 6.00 | {} |
| 無目標句 | free | 35 | 0 | 0.0 | 0 | 0.0 | 6.00 | {} |
| 無目標句 | ALL | 60 | 0 | 0.0 | 11 | 18.3 | 5.68 | {4: 11} |
| 加目標句 | under | 20 | 0 | 0.0 | 12 | 60.0 | 5.20 | {4: 12} |
| 加目標句 | partial | 5 | 0 | 0.0 | 0 | 0.0 | 6.00 | {} |
| 加目標句 | free | 35 | 0 | 0.0 | 4 | 11.4 | 5.66 | {4: 4} |
| 加目標句 | ALL | 60 | 0 | 0.0 | 16 | 26.7 | 5.53 | {4: 16} |

不可行輪次原因（加目標句，全部 316 輪）：gripper_empty 186、not_hold_target 102、clear 20、accessible 8。
第 1 輪不可行（層, 類別）：free gripper_empty 35；partial gripper_empty 4 / accessible 1；under clear 20。

計畫樣式（一次性統計，未存腳本；「目標」= 任務目標節點，「他」= 其他節點）：

| 版本 | 第 1 輪樣式 | 題數 |
|---|---|---|
| 無目標句 | grasp(目標) → remove(目標) | 36 |
| 無目標句 | grasp(目標) → place(目標) | 24 |
| 加目標句 | grasp(目標) → remove(目標) | 60 |

| 版本 | 最終可行計畫樣式 | 題數 |
|---|---|---|
| 無目標句 | remove(他) → grasp(目標) → place(目標) → remove(目標) → grasp(目標) | 11 |
| 加目標句 | remove(他) → grasp(目標) → place(目標) → remove(目標) → grasp(目標) | 12 |
| 加目標句 | grasp(目標) → place(目標) → remove(目標) → grasp(目標) | 4 |

## 解讀
- 事實：加目標句後第 1 輪 60/60 仍以放下目標結尾（全為 grasp(目標) → remove(目標)）；一次可行仍 0/60。
  6 次內可行 11→16（差 5 題，n=60，未做顯著性檢定）。所有可行計畫都比最短多 4 原子步（多一組 place+remove+… 冗餘）。
- 【待驗證假設】模型把 remove 當成「拿起後的收尾動作」接在 grasp 之後；動作清單中 remove 的存在可能誘發此樣式。
