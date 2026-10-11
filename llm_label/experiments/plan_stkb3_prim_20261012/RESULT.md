# 動作集 {pick, place} + 固定模板展開基本動作（stkb3_scene0001 一場）— 2026-10-12

## 設定（使用者定案）
- LLM 只輸出 pick / place（prompt 明寫 `Allowed actions: pick, place (no other actions)`）；程式固定展開：
  - pick(X,V) → move_above(X,V) → open → descend(X,V) → close → lift（預備點 = 重心正上方離桌 0.35 m）
  - place(X,table) → move_above(table) → descend(table) → open → lift
- 只有接近/到達物體（move_above、descend）帶視角。open 單一定義：拿著東西時須已下探到放置點。
- close 前置：在 X 重心、夾爪開、clear(X)、accessible_V(X)、X 重心在工作空間球內（球心 (0.35,0,0)、r=0.35 m）。
- 成功（拿起）：結束時拿著目標且末端在目標預備點。
- 任務句：`Pick up O<i> (<名詞>). The task is done when O<i> is held in the gripper and lifted to 0.35 m above the table.`
- 模型/解碼/輪數同前（llama3-llava-next-8b 4bit、純文字、greedy、max_new 400、最多 6 次生成）。
- 指令：`llm_label/plan_llava_prim.py stkb3_scene0001`；輸出 `data/eval/llm_label_plan_stkb3_prim/stkb3_scene0001/plans.json`
- 檢查器 `llm_label/plan_check_prim.py`，自我測試 8 案例全過。

## 結果（分母 3 題，排除項：無）
| 目標 | GT 名 | 最短（高階/基本動作） | 一次可行 | 6 次內可行 | 生成次數 |
|---|---|---|---|---|---|
| O0 | 008_pudding_box（被 O1 壓） | 3 / 14 | 否 | 否 | 6 |
| O1 | 004_sugar_box | 1 / 5 | 否 | 否 | 6 |
| O2 | 065-a_cups | 1 / 5 | 否 | 否 | 6 |

各題輸出（log 原文摘要）：
- O0：r1 `pick(O0) → place(O0)` 違反 clear；r2 改為 `pick(O1) → place(O1) → pick(O0) → place(O0)`（clear 已解）但以放下目標結尾；r3–r6 再追加 pick/place(O0)，仍以 place 結尾。
- O1：r1 `pick(O1) → place(O1)`；之後每輪在尾端追加一組 pick/place(O1)，仍以 place 結尾。
- O2：r1–r6 皆為 11 個 pick（依序走遍 12 個視角名、目標輪流 O2/O1/O0）+ 1 個 place；第 2 步即違反 open（拿著 O2 時在別的物體上方開夾爪）。

## 解讀
- 事實：3/3 不可行；O0、O1 第 1 輪輸出與 SYSTEM 裡的 JSON 範例結構完全相同（一個 pick 接一個 place）。
- 【待驗證假設】prompt 的輸出格式範例本身就是 `pick → place` 兩步，模型照抄範例結構；O2 的「走遍所有視角」可能是被場景文字逐視角列舉誘導。
