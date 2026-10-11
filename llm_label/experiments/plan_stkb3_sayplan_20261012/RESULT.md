# SayPlan 式 prompt（附錄 J 結構 + 附錄 K/L 式完整範例 + done）（stkb3_scene0001 一場）— 2026-10-12

## 依據（已核對原文）
- SayPlan（Rana et al., CoRL 2023, arXiv 2307.06135v2）附錄 J：Agent Role / Environment Functions（含 `done(): Call when the task is completed.`）
  / Environment State / Environment API / Output Response Format（chain_of_thought, reasoning, mode, command, plan）/ Example / Instruction /
  3D Scene Graph / Memory / Feedback；附錄 L：計畫 → 模擬器回饋 → 重規劃 → Plan Verified 的完整範例。LLM：GPT-4 / GPT-3.5。
- ProgPrompt（arXiv 2209.11302）：import 動作 + 物體清單 + 3 個固定可執行範例程式；消融：移除註解各指標明顯下降。LLM：GPT3/Codex。

## 設定（`llm_label/plan_llava_sayplan.py`，使用者 2026-10-12 同意）
- 依附錄 J 結構改寫（非逐字）：不放 expand/contract_node、mode/command（本場景 3 節點，只有 planning）。
- Environment Functions：pick(<object>, <view>) / place(<object>, "table") / done()；Environment State 含每視角 blocks / 左右 / 前後。
- 範例 2 個（測試題以外場景；計畫由 BFS 產生，chain_of_thought/reasoning 為固定模板句）：
  1. stkb3_scene0021 被壓目標 O0：naive `[pick(O0), done]` → 真實檢查器回饋（clear 違規）→ 最短計畫 → Plan Verified
  2. stkb3_scene0022 未被壓且不被擋的目標 O1：最短計畫 `[pick(O1), done]` → Plan Verified
- 檢查器 `llm_label/plan_check_sayplan.py`：done 須恰一次且在最後；done 時須拿著目標且在其預備點；pick/place 同 plan_check_prim。自我測試 8 案例全過。
- 一次輸出整份計畫；replan 回饋格式 `Scene Graph Simulator (Feedback): "<回饋>"`；最多 6 次生成；greedy；max_new_tokens 800。
- 第 1 輪 prompt 4089–4091 tokens。
- 輸出：`data/eval/llm_label_plan_stkb3_sayplan/stkb3_scene0001/plans.json`
- 非單一變因：整個 prompt 結構一起換，結果不能歸因到其中任一項。

## 結果（分母 3 題，排除項：無）
| 目標 | GT 名 | 最短（高階，不含 done） | 一次可行 | 最終可行 | 生成次數 | 最終計畫 |
|---|---|---|---|---|---|---|
| O0 | 008_pudding_box（被 O1 壓） | 3 | 否 | 是 | 2 | pick(O1) → place(O1) → pick(O0) → done |
| O1 | 004_sugar_box | 1 | 是 | 是 | 1 | pick(O1) → done |
| O2 | 065-a_cups | 1 | 是 | 是 | 1 | pick(O2) → done |

- O0 第 1 輪 = `[pick(O0, view_el30_az135), done]`（與範例 1 的 naive 計畫同結構），回饋後第 2 輪即為最短計畫。
- 3 題最終計畫長度皆等於最短；所有 pick 都用 view_el30_az135（= 範例使用的視角、也是 views 清單第一個）。

## 解讀
- 事實：前 5 個 prompt 版本第 1 輪 0 可行且皆以放下目標結尾；本版 2/3 第 1 輪可行、3/3 兩輪內可行且長度最短。
- 限制/待驗證：
  - 只有 3 題；且 O0 的第 1 輪錯誤與範例 1 的 naive 嘗試相同，模型可能在模仿範例的互動流程而非依場景圖推理【待驗證】。
  - 本場景無「部分視角被擋」的題目，視角選擇能力未被測到（全部用清單第一個視角）。

---

# 擴大到 stkb3 前 20 場（60 題）— 2026-10-12

指令：`llm_label/plan_llava_sayplan.py stkb3_scene0002 … stkb3_scene0020`（scene0001 沿用上節同腳本同設定的輸出；greedy 決定性）。
彙總：`llm_label/summarize_plans.py --root llm_label_plan_stkb3_sayplan`（本次擴充回饋類別、長度改用 n_high；以舊 root 重跑數字與先前完全相同）。
分母 60 題（20 場 × 3 節點），排除項：無（無 GEX；範例場景 0021/0022 不在測試集，程式會 raise）。
層：under = 有物體 on 在目標上；partial = 未被壓、1–11 視角被擋；free = 未被壓、12 視角皆不被擋。長度差 = 最終可行計畫高階步數（不含 done）− 最短。
最大 prompt 5315 tokens、最大輸出 276 tokens（未觸及 800 上限）。

| 版本 | 層 | 題數 | 一次可行 | 一次可行 % | 6 次內可行 | 6 次內可行 % | 平均生成次數 | 長度差分布 |
|---|---|---|---|---|---|---|---|---|
| 舊版（plan_stkb3_20261011） | under | 20 | 0 | 0.0 | 11 | 55.0 | 5.05 | {4: 11} |
| 舊版 | partial | 5 | 0 | 0.0 | 0 | 0.0 | 6.00 | {} |
| 舊版 | free | 35 | 0 | 0.0 | 0 | 0.0 | 6.00 | {} |
| 舊版 | ALL | 60 | 0 | 0.0 | 11 | 18.3 | 5.68 | {4: 11} |
| SayPlan 式 | under | 20 | 0 | 0.0 | 18 | 90.0 | 2.40 | {0: 18} |
| SayPlan 式 | partial | 5 | 2 | 40.0 | 3 | 60.0 | 3.40 | {0: 2, 2: 1} |
| SayPlan 式 | free | 35 | 35 | 100.0 | 35 | 100.0 | 1.00 | {0: 35} |
| SayPlan 式 | ALL | 60 | 37 | 61.7 | 56 | 93.3 | 1.67 | {0: 55, 2: 1} |
（舊版長度單位為原子步數，SayPlan 式為高階步數，長度差兩欄不可直接比。）

不可行輪次原因（SayPlan 式）：clear 20、JSON 14、accessible 7、open_midair 2、not_hold_target 1。
第 1 輪不可行：under clear 20；partial accessible 3。

## 觀察（一次性統計，未存腳本）
- 視角：全部 112 個 pick 都用 view_el30_az135（範例使用的視角、views 清單第一個），沒有任何一次換視角。
  - partial 一次可行的 2 題（0014 O2、0015 O2）是 view_el30_az135 剛好不被擋。
  - partial 失敗 2 題（0008 O2、0009 O1）與 0013 O1：view_el30_az135 被擋後，模型不換視角；0013 O1 改成先移開擋住者（多 2 步）才可行。
- JSON 失敗 14 輪全部含 `\_`（把 view 名稱的底線寫成 markdown 跳脫 `view\_el30\_az135`），屬無效 JSON 跳脫 → 解析失敗。
- 89 輪輸出在 JSON 之後自行續寫 `Scene Graph Simulator: Plan Verified` 等範例格式文字（不影響解析：只取第一個 JSON 物件）。
- under 失敗 2 題（0009 O0、0013 O0）：上層物在 view_el30_az135 也被第三物擋住，需要換視角或連鎖移開；模型未換視角，之後出現 JSON 失敗 / 中途手上有物又 pick。

## 解讀
- 事實：SayPlan 式 prompt 在同 60 題上，一次可行 0→37、6 次內可行 11→56，且 55/56 可行題為最短長度；「結尾放下目標」不再出現。
- 事實：視角選擇完全沒有發生（112/112 為同一視角）。
- 【待驗證假設】模型照抄範例的視角；範例的兩個計畫恰好都用 view_el30_az135（BFS 取清單第一個可行視角），沒有示範換視角。
