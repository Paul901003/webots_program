# LLaVA-NeXT 8B 一次輸出計畫 + 符號檢查回饋（stkb3 前 20 場）— 2026-10-11

## 設定
- 場景圖：`data/eval/llm_label_sg_perview/stkb3_scene0001..0020/scene_graph.json`（build_perview_sg.py，世界 xy 方向，commit b4765c4）
- 規劃：`llm_label/plan_llava.py`（llava-hf/llama3-llava-next-8b-hf，4bit nf4，純文字，greedy，max_new_tokens=400）
  - prompt：動作定義 + 節點（GT 名詞）+ on + 12 視角各自 blocks/左右/前後 + 任務 `Pick up O<i> (<名詞>).`（目標直接給 GT 節點）
  - 不可行 → 上一輪輸出 + 回饋接在對話後，最多 6 次生成（初次 + replan 5 次）
- 檢查器：`llm_label/plan_check.py`。schema 擴充（使用者 2026-10-11 同意）：`grasp(X,V)` 的 accessible 只看所選視角 V；
  `place(X,table,V)` 的 V 只記錄；`remove ≜ grasp + place`；目標條件：結束時 holding == 目標。
  回饋：clear 違規附「remove ... first」（照 schema §4 例）；accessible 違規只列違反條件與擋住者。
- 最短計畫：同規則 BFS（原子步數）。
- 輸出：`data/eval/llm_label_plan_stkb3/<scene>/plans.json`（每輪 prompt_tokens/raw/plan/check + build_meta）
- 耗時：23:20:43 起，約 2.1 s/次生成（438 s 時完成 198 次），全部 341 次生成。

## 結果（`llm_label/summarize_plans.py`）
分母：60 題 = 20 場 × 3 節點；排除項：無（20 場無 GEX）。
層（GT 判定）：under = 有物體 on 在目標上（最短 3 步）；partial = 未被壓、1–11 視角被擋（最短 1 步、需選對視角）；
free = 未被壓、12 視角都沒被擋（最短 1 步）。長度差 = 最終可行計畫原子步數 − 最短步數，只算最終可行題。

| 層 | 題數 | 一次可行 | 一次可行 % | 6 次內可行 | 6 次內可行 % | 平均生成次數 | 長度差分布 |
|---|---|---|---|---|---|---|---|
| under | 20 | 0 | 0.0 | 11 | 55.0 | 5.05 | {4: 11} |
| partial | 5 | 0 | 0.0 | 0 | 0.0 | 6.00 | {} |
| free | 35 | 0 | 0.0 | 0 | 0.0 | 6.00 | {} |
| ALL | 60 | 0 | 0.0 | 11 | 18.3 | 5.68 | {4: 11} |

不可行輪次原因（全部 330 輪）：gripper_empty 161、not_hold_target 141、clear 20、accessible 8。
第 1 輪不可行原因（層, 類別）：free gripper_empty 26 / not_hold_target 9；partial gripper_empty 4 / accessible 1；under clear 20。

計畫最後一步（一次性統計，未存腳本）：第 1 輪 60/60 的最後一步是對目標 place 或 remove（放下目標）；
全部 341 輪中 330 輪如此，另 11 輪最後一步是 grasp(目標) = 即 11 題可行者。
例（stkb3_scene0001 O1，最短 1 步）：r1 `grasp(O1) → remove(O1)`；r2 `grasp → place → remove`；r3–r6 `grasp → place → grasp → remove`（同一計畫重複）。
under 的 11 題可行計畫皆為 `remove(上層) → grasp(目標) → place(目標) → remove(目標) → grasp(目標)`（7 原子步，最短 3）。

## 解讀（只陳述事實；成因標記）
- 事實：所有第 1 輪計畫都在結尾放下目標，違反「結束時拿著目標」；回饋後模型只在尾端追加動作，free/partial 40 題 6 輪內 0 題可行。
- 【待驗證假設】模型把 "Pick up" 理解成「拿起再放下」或把 remove 誤解為獨立於 grasp 的動作；prompt 未明講目標狀態（結束時須拿著目標）。
- 這組數字反映的是此 prompt 下的行為，不代表規劃能力上限；改 prompt 前須另立規格。
