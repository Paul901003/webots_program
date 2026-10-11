# SayPlan 式 prompt 的兩個單一變因變體（stkb3 前 20 場，60 題）— 2026-10-12

基準 = `experiments/plan_stkb3_sayplan_20261012`（root `llm_label_plan_stkb3_sayplan`）。兩變體各自相對基準只改一處（使用者指示分開跑）：
- **ex2view**（`--ex2-view`，root `llm_label_plan_stkb3_sayplan_ex2view`）：範例 2 由 stkb3_scene0022 O1（12 視角不被擋，計畫用 view_el30_az135）
  換成 stkb3_scene0023 O2 gelatin box（未被壓；view_el30_az135、view_el45_az135 被 O1 擋），BFS 最短計畫 `[pick(O2, view_el30_az195), done]`；
  chain_of_thought 模板點出被擋視角與改選的視角。範例 1 不變。
- **jsonhint**（`--json-hint`，root `llm_label_plan_stkb3_sayplan_jsonhint`）：JSON 解析失敗且輸出含 `\_` 時，回饋改為
  `output is not valid JSON: "\_" is not a valid JSON escape; write view names with plain underscores, e.g. view_el30_az135`。解析器不放寬。
指令：`llm_label/plan_llava_sayplan.py [--ex2-view | --json-hint] --out-root <root> stkb3_scene0001 … stkb3_scene0020`
彙總：`llm_label/summarize_plans.py --root <root>`（本次加入 jsonhint 回饋類別 "is not valid JSON" → JSON）。
分母 60 題，排除項：無（無 GEX；範例場景 0021/0022/0023 不在測試集，程式會 raise）。層定義同基準。

## 結果
| 版本 | 層 | 題數 | 一次可行 | 一次可行 % | 6 次內可行 | 6 次內可行 % | 平均生成次數 | 長度差分布 |
|---|---|---|---|---|---|---|---|---|
| 基準 | under | 20 | 0 | 0.0 | 18 | 90.0 | 2.40 | {0: 18} |
| 基準 | partial | 5 | 2 | 40.0 | 3 | 60.0 | 3.40 | {0: 2, 2: 1} |
| 基準 | free | 35 | 35 | 100.0 | 35 | 100.0 | 1.00 | {0: 35} |
| 基準 | ALL | 60 | 37 | 61.7 | 56 | 93.3 | 1.67 | {0: 55, 2: 1} |
| ex2view | under | 20 | 0 | 0.0 | 2 | 10.0 | 5.60 | {0: 2} |
| ex2view | partial | 5 | 0 | 0.0 | 0 | 0.0 | 6.00 | {} |
| ex2view | free | 35 | 0 | 0.0 | 0 | 0.0 | 6.00 | {} |
| ex2view | ALL | 60 | 0 | 0.0 | 2 | 3.3 | 5.87 | {0: 2} |
| jsonhint | under | 20 | 0 | 0.0 | 18 | 90.0 | 2.40 | {0: 18} |
| jsonhint | partial | 5 | 2 | 40.0 | 2 | 40.0 | 4.00 | {0: 2} |
| jsonhint | free | 35 | 35 | 100.0 | 35 | 100.0 | 1.00 | {0: 35} |
| jsonhint | ALL | 60 | 37 | 61.7 | 55 | 91.7 | 1.72 | {0: 55} |

| 版本 | 總生成輪 | JSON 解析失敗輪 | 輸出含 `\_` 的輪 | pick 視角使用次數（可解析計畫） |
|---|---|---|---|---|
| 基準 | 100 | 14 | 20 | view_el30_az135: 112 |
| ex2view | 352 | 348 | 295 | view_el30_az195: 3, view_el30_az240: 3 |
| jsonhint | 103 | 21 | 26 | view_el30_az135: 102 |

不可行輪次原因：ex2view JSON 348、clear 2；jsonhint clear 22、JSON 21、accessible 5。

## 離線補充分析（一次性，未存腳本；不重跑，只重新解析第 1 輪）
把第 1 輪原始輸出的 `\_` 換成 `_` 後用同一檢查器判定（反事實：只看「若解析器容忍 `\_`」第 1 輪的計畫內容；之後的輪次依賴回饋，無法離線重現）：

| 版本 | under 第 1 輪可行 | partial 第 1 輪可行 | free 第 1 輪可行 | 第 1 輪 pick 視角 |
|---|---|---|---|---|
| 基準 | 0/20 | 2/5 | 35/35 | view_el30_az135: 60 |
| ex2view | 0/20 | 4/5 | 35/35 | view_el30_az195: 55, view_el30_az240: 5 |

## 解讀
- 事實：ex2view 的第 1 輪 pick 視角 55/60 = 範例 2 用的 view_el30_az195（基準 60/60 = 範例用的 view_el30_az135）。
  視角隨範例的視角整體移動，與該題目標在哪些視角被擋無一致對應（例：0015 O2 在 view_el30_az195 被擋仍選它）。
- 事實：ex2view 的輸出幾乎都把底線寫成 `\_`（295/352 輪），導致 JSON 失敗 348/352、6 次內可行 2/60；若容忍 `\_`，第 1 輪 partial 2/5→4/5。
- 事實：jsonhint 對結果幾乎無影響（6 次內 56→55）；回饋指出 `\_` 後，JSON 失敗輪 14→21，模型未因回饋改正。
- 事實：ex2view 的第 1 輪 chain_of_thought 照抄範例 2 的句型（如對被壓的 O0 寫 "nothing is ontop_of O0"、"O1 blocks O0 in view_el30_az135"）。
- 【待驗證假設】ex2view 範例的 chain_of_thought 含 view 名稱（基準範例的 CoT 不含），模型在自由文字中以 markdown 方式寫底線並延續到 JSON 欄位。
