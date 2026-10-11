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
