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

## prompt 定案（使用者 2026-10-22）
- **只放範例 1**（0021 O0）：0022 做不出範例 2；SayPlan 原文（App. K/L）亦只有 1 個範例任務。與基準 `plan_llava_sayplan.py`（2 個範例）不同 → 另一變因。
- **Environment State 加回 `inside_hand`**（同基準與 SayPlan App. J）；先前版本漏掉是撰寫時多刪。場景圖重新規劃時不更新（同 SayPlan：附錄 A「during iterative replanning only the Feedback component gets updated」）；初始無物體 inside_hand ＝ 夾爪空（檢查器 hold=None）。
- 產生範例 1：oracle 呼叫 4、MoveIt 碰撞檢查 279（單一關節狀態的有效性檢查，非路徑規劃）。BFS 同上節。
- 完整第一輪 prompt：`llm_label/plan_llava_geo.py <scene> --show-prompt` 印出（不載模型、不寫檔）。

### 與 SayPlan 原文的差異（逐段核對 arXiv 2307.06135v2 App. A/J/L、Table 17 註；使用者決定：**全部保留**）
分類：必要＝本任務無此元素；可選＝設計選擇；未知＝原文未寫。

| # | 項目 | SayPlan 原文 | 本版 | 分類 |
|---|---|---|---|---|
| A1 | Agent Role | environment；explore by expanding nodes；the agent | tabletop scene；無 explore 句；robot arm with a two-finger gripper | 必要 |
| B1 | 動作集 | goto/access/pickup/release/turn_on/off/open/close/done | pick/place/done | 必要 |
| B2 | 前置條件 | 只以「accessible」帶過 | pick 明寫「gripper holds nothing and no object is ontop_of」 | 可選（沿用基準） |
| B3 | 運動規劃句 | 無 | pick 附「motion planner must also find a collision-free grasp…」 | 可選（本版新增） |
| B4 | 放下 | release at an asset node | place(<object>, "table") free spot | 必要 |
| C1 | Environment State | ontop_of/inside_of/inside_hand/closed/open/on/off/accessible | ontop_of/inside_hand | 必要 |
| C2 | Environment API | expand_node/contract_node/verify_plan | 無（verify 由程式自動呼叫） | 必要 |
| D1 | 輸入欄位 | Instruction/3D Scene Graph/Memory/Feedback | 無 Memory、無 Feedback 欄位 | Memory 必要 |
| D2 | 重新規劃時輸入 | 只更新 Feedback 欄位 | assistant 原文 + user 回饋逐輪累加 | 可選（沿用基準） |
| D3 | json.loads 句位置 | 最後（Feedback 之後） | Output Response Format 之後、範例之前 | 可選 |
| D4 | 「Now solve the new task.」 | 無 | 有 | 可選（基準） |
| D5 | chat 角色包裝 | 未寫 | 單一 Llama-3 user 訊息 | 未知 |
| E1 | 範例 | 1 任務：K 搜尋 + L 重新規劃 | 1 範例：只有重新規劃 | 必要 |
| E2 | 回饋內容 | 只說失敗（"coffee mug is not accessible"） | clear 違規附解法（"pick O1 and place it on the table first"）；幾何阻擋只說 "O_z is in the way" | 可選（沿用基準檢查器） |
| E3 | 範例中的錯誤 | 漏開衣櫃 | 程式構造的 naive [pick(目標), done] | 可選 |
| E4 | 範例發言格式 | `SayPlan [Mode->Planning]:` 非 JSON 文字 | `Planner:` + JSON | 可選（原文附錄 A 要 JSON、範例非 JSON） |
| E5 | 計畫格式 | `[goto(x) > access(y) > … > done]` | JSON 物件列表 | 可選（基準） |
| E6 | Path Planner 行 | 有 | 無 | 必要 |
| E7 | chain_of_thought | 自然語句 | 固定模板句 | 可選 |
| E8 | 範例 Memory 行 | 有 | 無 | 必要 |
| F1 | 場景圖 | room/pose/agent/asset/object + links；物體 id＝名字；affordances/attributes | nodes(id O<i>, name, state)；無 links/agent | 部分必要；id 寫法可選 |
| F2 | 任務句 | 自然語言（make a coffee for Tom…） | 「Pick up O<i> (<noun>). The task is done when O<i> is held in the gripper.」 | 可選 |
| G1 | LLM | GPT-4（另 GPT-3.5） | LLaVA-NeXT 8B 4bit 純文字 | 必要 |
| G2 | 解碼 | 未寫 | greedy | 未知 |
| G3 | 重新規劃上限 | 5 次（Table 17 註） | 生成 6 次＝初次 + 5 | 一致 |
| G4 | 靜態 prompt 長度 | ≈3900 tokens | 未量 | — |
| D6 | 格式句（2026-10-22 加，commit a905e5d） | 無 | HEADER 末「Write plain text, not Markdown: never put a backslash before an underscore.」 | 可選（本版新增） |

- E2、D2 對結果的影響【待驗證假設】，無數據。
- 範例 1 與測試題 scene0001 O0 同型（目標被一物壓），對「推理 vs 模仿範例」分辨力有限。

## 結果：stkb3_scene0001（2026-10-22 12:06，commit 23468f3 的程式；只放範例 1）
指令：`ROS_DOMAIN_ID=58 llm_label/plan_llava_geo.py stkb3_scene0001`（domain 58 Bullet + camfix）。
輸出：`data/eval/llm_label_plan_stkb3_geo/stkb3_scene0001/plans.json`。分母 3 題，排除項：無；無解判定 0 題。
範例產生：oracle 4 次、MoveIt 碰撞檢查 279。第一輪 prompt 716–718 tokens。

| 目標 | GT 名 | 無解 | 最短（高階步數，不含 done） | 第一輪可行 | 6 次內可行 | 生成次數 | 最終計畫 | 長度差 | oracle（LLM 檢查）/ MoveIt 檢查 | oracle（無解判定+BFS）/ MoveIt 檢查 |
|---|---|---|---|---|---|---|---|---|---|---|
| O0 | 008_pudding_box（被 O1 壓） | 否 | 3 | 否（clear 違規） | 是 | 2 | pick(O1) → place(O1) → pick(O0) → done | 0 | 2 / 84 | 6 / 470 |
| O1 | 004_sugar_box | 否 | 1 | 是 | 是 | 1 | pick(O1) → done | 0 | 1 / 28 | 3 / 207 |
| O2 | 065-a_cups | 否 | 1 | 是 | 是 | 1 | pick(O1) → place(O1) → pick(O2) → done | **+2** | 2 / 179 | 3 / 330 |

- 第一輪可行 2/3、6 次內可行 3/3；長度等於最短 2/3。
- O0 第 1 輪 = 範例 1 的 naive 計畫（含 chain_of_thought 逐字相同）；回饋後第 2 輪 = 範例 1 修正後計畫的句型。
- O2：O2 無任何物體壓著，模型仍先搬 O1（chain_of_thought「pick O1 and place it on the table first」，reasoning 寫「using … the feedback from the simulator」但當時無回饋）。檢查器判可行（計畫合法），但多 2 步。
- **模型輸出越過自己的 JSON 繼續編寫對話**：O0 第 1 輪、O1 第 1 輪的原文在計畫 JSON 之後自行寫出「Scene Graph Simulator (Feedback): "…"」與第二段 Planner（2 個 `Planner:`）；其餘輪次以自寫的「Scene Graph Simulator: Plan Verified」結尾。解析只取第一個 JSON 物件（`plan_llava.parse`），故不影響判定。基準 scene0001 四輪亦各含 1 個 `Planner:` 與 1 個「Scene Graph Simulator」字樣，但無自編 Feedback 段。
- 與基準 `llm_label_plan_stkb3_sayplan/stkb3_scene0001`（O0 2 次、O1/O2 1 次、長度皆最短）比：本版 O2 多 2 步。差異變因多（範例數、動作集、場景圖內容、任務句、可夾性來源），不可歸因【待驗證假設：缺少「未被壓直接 pick」範例使模型套用範例 1 的流程】。
- 只有 1 場 3 題，數字不具統計意義。

## 結果：兩範例版（範例 2 = 0021 O1 直接 pick），stkb3_scene0001（2026-10-22 12:16，commit 1ae2736）
指令：`ROS_DOMAIN_ID=58 llm_label/plan_llava_geo.py stkb3_scene0001`。輸出：`data/eval/llm_label_plan_stkb3_geo_ex2/stkb3_scene0001/plans.json`。
與上節單範例版只差範例 2（同程式其餘部分、同 transformers 5.17.0、greedy）。分母 3 題，排除項：無；無解判定 0 題。
範例產生：oracle 4、MoveIt 碰撞檢查 279（範例 2 的 oracle 查詢命中範例 1 BFS 的快取）。第一輪 prompt 904–906 tokens。

| 目標 | GT 名 | 最短 | 第一輪可行 | 6 次內可行 | 生成次數 | 每輪結果 | oracle（LLM）/ MoveIt | oracle（無解+BFS）/ MoveIt |
|---|---|---|---|---|---|---|---|---|
| O0 | 008_pudding_box（被 O1 壓） | 3 | 否 | 否 | 6 | 6/6 解析失敗 | 0 / 0 | 6 / 470 |
| O1 | 004_sugar_box | 1 | 否 | 否 | 6 | 6/6 解析失敗 | 0 / 0 | 3 / 207 |
| O2 | 065-a_cups | 1 | 否 | 否 | 6 | 6/6 解析失敗 | 0 / 0 | 3 / 330 |

- **18/18 輪解析失敗，原因（已核對 raw）**：模型把 key 寫成 `"chain\_of\_thought"`（底線前加反斜線，markdown 跳脫）；`\_` 不是合法 JSON 跳脫 → `json.JSONDecoder.raw_decode` 失敗 → `plan_llava.parse` 回 None → 回饋「output has no non-empty JSON list under key "plan"」。
  單範例版 4 輪、基準 scene0001 4 輪的 raw 都沒有 `\_`（0/4、0/4）；三次執行 transformers 版本相同（5.17.0）。
- 回饋未說明 JSON 錯在哪；模型第 2–6 輪 chain_of_thought 寫「the feedback says the plan is empty」，輸出與第 1 輪幾乎相同（greedy）。
- 未解析的計畫內容（僅描述 raw 文字，未經檢查器）：O0 第 1 輪 = [pick(O0), done]，chain_of_thought 寫「nothing is ontop_of O0」（與場景圖 O1 ontop_of O0 不符，句型同範例 2）；O1、O2 = [pick(目標), done]。
- 先前基準變體 ex2view（plan_stkb3_sayplan_variants_20261012）也記錄過同一 `\_` 現象，當時為【待驗證假設】：範例 CoT 的寫法使模型以 markdown 寫底線。本次範例 2 的 CoT 與範例 1 同樣含「ontop_of」，為何此版觸發仍【待驗證】。

## 結果：兩範例版 + 格式句（D6），stkb3_scene0001（2026-10-22 13:05，commit a905e5d）
指令：`ROS_DOMAIN_ID=58 llm_label/plan_llava_geo.py stkb3_scene0001`。輸出：`data/eval/llm_label_plan_stkb3_geo_ex2_plain/stkb3_scene0001/plans.json`。
與上節兩範例版只差 HEADER 末一句（D6）；解析仍用 `plan_llava.parse`（不容忍 `\_`）。分母 3 題，排除項：無；無解判定 0 題。
範例產生：oracle 4、MoveIt 碰撞檢查 279。第一輪 prompt 920–922 tokens。

| 目標 | GT 名 | 最短 | 第一輪可行 | 6 次內可行 | 生成次數 | 最終計畫 | 長度差 | raw 含 `\_` 輪數 | 解析失敗輪數 | oracle（LLM）/ MoveIt | oracle（無解+BFS）/ MoveIt |
|---|---|---|---|---|---|---|---|---|---|---|---|
| O0 | 008_pudding_box（被 O1 壓） | 3 | 否（clear 違規） | 是 | 2 | pick(O1) → place(O1) → pick(O0) → done | 0 | 0/2 | 0/2 | 2 / 84 | 6 / 470 |
| O1 | 004_sugar_box | 1 | 是 | 是 | 1 | pick(O1) → done | 0 | 0/1 | 0/1 | 1 / 28 | 3 / 207 |
| O2 | 065-a_cups | 1 | 是 | 是 | 1 | pick(O2) → done | 0 | 0/1 | 0/1 | 1 / 151 | 3 / 330 |

- 加 D6 後 `\_` 0/4 輪（上節 18/18）、解析失敗 0/4。第一輪可行 2/3、6 次內可行 3/3、長度等於最短 3/3。
- O0 第 1 輪 chain_of_thought 寫「nothing is ontop_of O0」（與場景圖不符，句型同範例 2），計畫 [pick(O0), done]；回饋後第 2 輪 = 範例 1 修正後句型。
- 與單範例版（llm_label_plan_stkb3_geo）比：O2 由多 2 步變為最短。但兩版差兩處（範例 2、D6），不可單獨歸因範例 2。
- O2 的 LLM 檢查 MoveIt 次數 151 與 BFS 側不同，因兩者是不同 Oracle 物件（每個各自快取；同查詢重算）。
- scene0001 前兩題與兩範例同型，只有 3 題，數字不具統計意義。

## 擴大：stkb3 前 20 場 60 題（兩範例 + D6，commit a905e5d；2026-10-22）
指令：scene0002 先單獨跑（檢查：`\_` 0/4、解析失敗 0/4、oracle 無錯、1 分 44 秒）→ `ROS_DOMAIN_ID=58 llm_label/plan_llava_geo.py stkb3_scene0003 … stkb3_scene0020`（13:55:53–14:33:40，模型載入一次）；scene0001 沿用上節輸出（同 commit）。
彙總：`llm_label/summarize_plans_geo.py --root llm_label_plan_stkb3_geo_ex2_plain --baseline llm_label_plan_stkb3_sayplan`（腳本以基準 60 題核對，數字與 2026-10-12 RESULT 一致）。
分母 60 題（20 場 × 3）；**排除項：無解 15 題（只剩目標仍不可夾 → 回覆「無法完成規劃」，不呼叫 LLM）自可行率分母扣除**；範例場景 0021 不在測試集。
層：under = 有物體 on 在目標上；free = 沒被壓（基準 partial 併入 free）。長度差 = 最終可行計畫高階步數 − 最短。

| 版本 | 層 | 題數 | 無解 | 送 LLM | 第一輪可行 | 第一輪可行 % | 6 次內可行 | 6 次內可行 % | 平均生成次數 | 長度差分布 |
|---|---|---|---|---|---|---|---|---|---|---|
| 本版 geo_ex2_plain | under | 20 | 6 | 14 | 2 | 14.3 | 13 | 92.9 | 2.14 | {0: 13} |
| 本版 geo_ex2_plain | free | 40 | 9 | 31 | 28 | 90.3 | 30 | 96.8 | 1.29 | {0: 30} |
| 本版 geo_ex2_plain | ALL | 60 | 15 | 45 | 30 | 66.7 | 43 | 95.6 | 1.56 | {0: 43} |
| 基準 sayplan | under | 20 | 0 | 20 | 0 | 0.0 | 18 | 90.0 | 2.40 | {0: 18} |
| 基準 sayplan | free（含 partial） | 40 | 0 | 40 | 37 | 92.5 | 38 | 95.0 | 1.30 | {0: 37, 2: 1} |
| 基準 sayplan | ALL | 60 | 0 | 60 | 37 | 61.7 | 56 | 93.3 | 1.67 | {0: 55, 2: 1} |

- 本版不可行輪次原因：clear 19、in_the_way 6、not_hold_target 2（共 70 輪）；第 1 輪不可行：(under, clear) 12、(free, clear) 2、(free, in_the_way) 1。raw 含 `\_` 0/70。
- oracle / MoveIt 碰撞檢查：LLM 側 60 / 14121；參考側（無解判定 + BFS）186 / 31925。
- **兩版分母不同（本版扣 15 題無解）、可夾性來源不同，百分比不可直接比較。**

### 無解 15 題（只剩目標仍不可夾）
| 場景 | 目標 | GT 名 | under | 候選數 | MoveIt 檢查 | 被拒（有 IK）紀錄數 |
|---|---|---|---|---|---|---|
| 0003 | O2 | 019_pitcher_base | 否 | 2 | 0 | 0 |
| 0004 | O2 | 042_adjustable_wrench | 否 | 8 | 0 | 0 |
| 0006 | O0 | 071_nine_hole_peg_test | 是 | 2 | 0 | 0 |
| 0006 | O2 | 030_fork | 否 | 8 | 0 | 0 |
| 0007 | O0 | 071_nine_hole_peg_test | 是 | 2 | 0 | 0 |
| 0009 | O2 | 053_mini_soccer_ball | 否 | 2 | 0 | 0 |
| 0010 | O0 | 071_nine_hole_peg_test | 是 | 2 | 0 | 0 |
| 0012 | O1 | 065-h_cups | 否 | 14 | 273 | 28 |
| 0014 | O0 | 071_nine_hole_peg_test | 是 | 2 | 0 | 0 |
| 0014 | O1 | 065-j_cups | 否 | 14 | 233 | 22 |
| 0014 | O2 | 052_extra_large_clamp | 否 | 2 | 0 | 0 |
| 0015 | O2 | 003_cracker_box | 否 | 8 | 0 | 0 |
| 0017 | O0 | 071_nine_hole_peg_test | 是 | 2 | 0 | 0 |
| 0017 | O1 | 065-h_cups | 否 | 14 | 254 | 26 |
| 0019 | O0 | 071_nine_hole_peg_test | 是 | 2 | 0 | 0 |

- 12 題 MoveIt 檢查 0：候選數 2 者＝兩軸皆 > MAX_W（候選全略過）；候選數 8 者（扳手、叉子、餅乾盒）有一軸可用但未進入 try_ik，原因為 table_clearance_unreachable 或無 IK 解——**oracle 回傳未記錄 reason，無法區分【待查】**。
- 3 題杯子（065-h ×2、065-j）有檢查但全被拒；是否同 0022 杯子的「下探時內指節碰杯」【待驗證，未讀被拒紀錄】。
- 候選只看整體 OBB 寬度（局部可夾處不在候選內）的限制仍在。

### 非無解但 BFS 無解 2 題（無解判定只測「只剩目標」，未涵蓋）
| 場景 | 目標 | 情況 | LLM 6 輪 |
|---|---|---|---|
| 0006 | O1 009_gelatin_box（在 O0 九孔插板上） | 全在場時 pick(O1) 被 O0 擋；O0 被 O1 壓且本身超寬 → 無計畫 | 6 輪在 [pick O1…] 與 [pick O0…] 兩計畫間交替 |
| 0012 | O0 008_pudding_box（被 O1 壓） | pick(O1) 被 O0（支撐物）擋 → 無計畫 | 6 輪在 [pick O1, place, pick O0] 與 [pick O0, place, pick O1] 交替 |

- 扣掉這 2 題，BFS 有解 43 題 6 次內全部可行，且長度皆等於最短。
- 【待決】無解判定是否改為「BFS 無解即回覆無法完成規劃」（規格目前只測只剩目標）。

### 其他觀察
- under 第一輪即可行 2 題（0005 O0、0008 O0）：直接給出 [pick O1, place O1, pick O0, done]。
- free 第一輪 clear 違規 2 題（0013 O1、0020 O1，皆為在 O0 上的鮪魚罐）：第 1 輪拿 O0（非目標）→ 第 2 輪改成 pick O1 → place O1 → pick O0（done 時拿 O0，not_hold_target）→ 第 3 輪 [pick O1, done]。
- 已核對：20 場的 on 關係全部恰為 on(O1,O0)（與範例 0021 同結構）→ under 題全是 O0、O1 皆是「在 O0 上」，題型與兩範例一一對應，對「推理 vs 模仿範例」分辨力有限。

### 結論與第一輪行為（2026-10-22 與使用者討論後整理）
- **主要結果：迭代規劃可改正計畫。** BFS 有解 43 題，6 次內 43/43 可行、長度皆最短；生成次數 1 次 30 題、2 次 11 題（皆 under，clear 回饋後改正）、3 次 2 題（0013 O1、0020 O1）。
- 第一輪觀察（分母 45 題送 LLM）：41/45 第一輪 chain_of_thought 寫「nothing is ontop_of <目標>」並排 [pick(目標), done]；其中 under 14 題有 12 題如此（與場景圖 on(O1,O0) 矛盾），需靠 clear 回饋改正。
  例外 4 題：0005 O0、0008 O0 第一輪寫「O1 is ontop_of O0 -> pick O1 and place it on the table first」（正確）；0013 O1、0020 O1 寫「O1 is ontop_of O0 -> pick O0 … first」（方向相反）。
- 幾何阻擋回饋（「O_z is in the way」）6 輪全部出現在 BFS 無解的 2 題（0006 O1、0012 O0）；**本 60 題中沒有「有解且需要靠幾何回饋改正」的題目，MoveIt 回饋的改正能力未被測到。**

## 夾取規劃診斷與修正：--entry-hull（2026-10-22，commit c2ae11d）
**原因（已量測）**：`stage1d_shortside.entry_point` 取「沿接近方向射線與原始網格的第一個交點」。杯口朝上的空心杯，射線自杯口穿入、第一交點是杯子內底
（0022 065-j：入射 z 0.048，杯口 0.116；0012 065-h：0.047 / 0.114）→ 夾取點落到杯底附近，杯身高出指墊頂約 4 cm。
全開時兩內指節間隙（FK，凸包與原網格相同）：指墊頂上方 0.002 / 0.012 / 0.022 / 0.042 / 0.062 / 0.082 m → 0.143 / 0.126 / 0.109 / 0.075 / 0.041 / 0.014 m；杯徑 0.072–0.106 → 下探撞內指節
（修正前 4 個杯子：被拒階段幾乎全為 line_moveit，接觸對 左/右 inner_knuckle ↔ 杯子）。
**修正**：`grasp_gen_v3 --entry-hull` 入射點改對目標網格凸包打射線（＝整體外形，亦與 Bullet 對 world 物體所用形狀一致）；`grasp_oracle` 固定開啟。其他規則不變。
診斷工具：`llm_label/exec/diag_grasp_reject.py`（唯讀，評估全部候選，不在第一個可行處停）；第二步原始輸出 `diag_entry_hull_20261022.txt`（本目錄）。

### 結果（分母：原 17 題卡在夾取的物體 + scene0001 對照 3 個）
| 場景 | 物體 | 在場 | 修正前 | 修正後 | 原因（數據） |
|---|---|---|---|---|---|
| 0012 | O1 065-h_cups | 只有 O1 | 不可夾 | **可夾**（12/14 候選） | 入射 z 0.047→0.114；其餘 2 個 IK 問題，無碰撞 |
| 0014 | O1 065-j_cups | 只有 O1 | 不可夾 | **可夾**（10/14） | 其餘 4 個無 IK 解 |
| 0017 | O1 065-h_cups | 只有 O1 | 不可夾 | **可夾**（10/14） | 其餘無 IK / 下探 IK |
| 0022 | O1 065-j_cups | 只有 O1 | 不可夾 | **可夾**（11/14） | 同上 |
| 0012 | O1 065-h_cups | 全部（在 O0 上） | 不可夾（blockers O0） | **可夾**（10/14，δ 0.010–0.015） | 被拒為合爪碰 O0、上抬後通過 → **0012 O0 變為有解** |
| 0006 | O1 009_gelatin_box | 全部（在 O0 插板上） | 不可夾 | 不可夾 | 被拒 22 筆全為**下探**時指墊 ↔ O0；上抬規則只在合爪階段觸發 |
| 0003 | O2 019_pitcher_base | 只有 O2 | 無候選 | 無候選 | 寬 0.144 / 0.150 > MAX_W 0.12 |
| 0004 | O2 042_adjustable_wrench | 只有 O2 | 不可夾 | 不可夾 | 短軸 7 候選全 table_clearance_unreachable（物體高 0.015）；長軸 0.203 > MAX_W |
| 0006 | O0 071_nine_hole_peg_test | 只有 O0 | 無候選 | 無候選 | 0.131 / 0.152 > MAX_W |
| 0006 | O2 030_fork | 只有 O2 | 不可夾 | 不可夾 | 短軸全 table_clearance_unreachable（高 0.016）；長軸 0.197 > MAX_W |
| 0007 | O0 071_nine_hole_peg_test | 只有 O0 | 無候選 | 無候選 | 同上插板 |
| 0009 | O2 053_mini_soccer_ball | 只有 O2 | 無候選 | 無候選 | 0.125 / 0.126 > MAX_W 0.12（< 全開淨寬 0.1285） |
| 0010 | O0 071_nine_hole_peg_test | 只有 O0 | 無候選 | 無候選 | 同上插板 |
| 0014 | O0 071_nine_hole_peg_test | 只有 O0 | 無候選 | 無候選 | 同上插板 |
| 0014 | O2 052_extra_large_clamp | 只有 O2 | 無候選 | 無候選 | 0.165 / 0.202 > MAX_W |
| 0015 | O2 003_cracker_box | 只有 O2 | 不可夾 | 不可夾 | 短軸 7 候選全 no_valid_ik（夾取點 z 0.161–0.183）；長軸 0.164 > MAX_W |
| 0017 | O0 071_nine_hole_peg_test | 只有 O0 | 無候選 | 無候選 | 同上插板 |
| 0019 | O0 071_nine_hole_peg_test | 只有 O0 | 無候選 | 無候選 | 同上插板 |
| 0001 | O0 008_pudding_box（對照） | O0、O2 | 可夾 | 可夾 | — |
| 0001 | O1 004_sugar_box（對照） | 全部 | 可夾（long θ75） | 可夾（第一個可行 long θ75，同前） | — |
| 0001 | O2 065-a_cups（對照） | 全部 | 可夾（short θ90，夾取點 z 0.057） | 可夾（short θ90，夾取點 z 0.058） | 入射點改變、δ 隨之改變，夾取點高度幾乎相同 |

- 修正救回：4 個杯子（單獨在場）＋ 0012 O1 疊放情況 → 原無解 15 題中 3 題（0012 O1、0014 O1、0017 O1）變可夾，BFS 無解的 0012 O0 預期變有解（**LLM 60 題尚未用新規則重跑**）。
- 仍不可夾 13 題（以只剩目標計 12 題 + 0006 O1 疊放）：超過 MAX_W 9（插板 ×6、水壺、足球、大夾子）、扁平物 table_clearance_unreachable 2（扳手、叉子）、無 IK 1（餅乾盒）、下探碰支撐物 1（0006 果凍盒）。
- 足球 0.125–0.126 小於全開淨寬 0.1285，是被 MAX_W 0.12 的餘量擋掉。

## 修正：--clear-support（2026-10-22，commit b504b35；使用者「不碰到支撐物的才該進入選項」）
候選產生時指墊最低點須 ≥ max(桌面 0, 在場支撐物網格最高點) + TABLE_CLEAR 0.005（原本只對桌面）；`grasp_oracle`、診斷工具固定開啟（同時開 --entry-hull）。
原始輸出：`diag_clear_support_20261022.txt`（本目錄）。分母：0006 O1 + 疊放對照 4 個（皆三物體在場）。

| 場景 | 物體 | 指墊最低高度下限 | 修正前 | 修正後（可行候選數 / 14） | 第一個可行候選 | 被拒（全部候選合計） |
|---|---|---|---|---|---|---|
| 0006 | O1 009_gelatin_box（在插板上） | 0.046 | 不可夾（下探 22 筆撞 O0） | **可夾**（11） | short θ90，夾取點 z 0.095，δ 0.040 | 合爪碰 O0 32、合爪完成碰 O0 4、下探 IK 2 |
| 0001 | O1 004_sugar_box（對照） | 0.044 | 可夾 | 可夾（3） | long θ75，z 0.177（同前） | 其餘無 IK |
| 0002 | O1 065-e_cups（對照） | 0.044 | 可夾 | 可夾（8） | short θ90，z 0.095 | 合爪碰 O0 34、下探 IK 2 |
| 0012 | O1 065-h_cups（對照） | 0.044 | 可夾（entry-hull 後） | 可夾（11） | short θ90，z 0.089 | 合爪碰 O0 19、合爪完成碰 O0 15、相機 4 |
| 0021 | O1 007_tuna_fish_can（對照） | 0.211 | 可夾（short θ60 δ 0.035） | 可夾（4） | short θ60，δ 0.035（同前） | 合爪碰 O0 10 |

- 0006 O1 最終夾取點 z 0.095（指墊 0.060–0.130），與果凍盒（頂 0.071）重疊約 1.1 cm，接近 MIN_OVERLAP 0.01 下限；Webots 實際能否夾起【未驗證】。
- 上抬超過下限（0.046）仍需再抬，是因合爪時指墊沿 z 下移：FK 量得 finger 0 → 0.3 時指墊範圍（tool0 z）0.142–0.212 → 0.158–0.228（往物體方向 1.6 cm），由既有「合爪碰支撐物上抬」規則處理。
- 對照組 4 個仍可夾，第一個可行候選與修正前相同（0001、0021 已比對）。

### 不處理、照實記錄的限制（使用者 2026-10-22 決定）
| 原因 | 物體 | 數據 |
|---|---|---|
| 寬度 > MAX_W 0.12（候選略過） | 九孔插板 ×6、水壺、足球、大夾子 | 插板 0.131/0.152、水壺 0.144/0.150、大夾子 0.165/0.202、足球 0.125/0.126（足球 < 全開淨寬 0.1285，被 MAX_W 餘量擋） |
| 扁平：table_clearance_unreachable | 扳手（高 0.015）、叉子（高 0.016） | 指墊須離桌 ≥ 5 mm 且與物體重疊 ≥ 1 cm，物體太矮無解 |
| 無 IK 解 | 餅乾盒 | 短軸 7 候選全 no_valid_ik（夾取點 z 0.161–0.183）；長軸 0.164 > MAX_W |

## g2：新夾取規則重跑 60 題 + 規劃次數與耗時（2026-10-22，commit 17f0187 程式；彙總 4141ea0 + 對照修正）
指令：scene0002 先單獨跑（範例一致性檢查通過：範例文字與 llm_label_plan_stkb3_geo_ex2_plain 相同；計時欄位寫入）→ `ROS_DOMAIN_ID=58 llm_label/plan_llava_geo.py stkb3_scene0001 stkb3_scene0003 … stkb3_scene0020`。
輸出：`data/eval/llm_label_plan_stkb3_geo_ex2_plain_g2/<scene>/plans.json`。與上一版（geo_ex2_plain）**只差夾取規則**（oracle 加 --entry-hull、--clear-support）。
彙總：`llm_label/summarize_plans_geo.py --root llm_label_plan_stkb3_geo_ex2_plain_g2 --baseline llm_label_plan_stkb3_geo_ex2_plain --per-task`。
分母 60 題；**排除項：無解 12 題（只剩目標仍不可夾，不呼叫 LLM）自可行率分母扣除**。耗時為 time.perf_counter 秒，Σt_check 含 oracle / MoveIt；範例產生 8.7 s、模型載入 3.3 s（scene0002 那次）不計入各題。

| 版本 | 層 | 題數 | 無解 | 送 LLM | 第一輪可行 | 第一輪可行 % | 6 次內可行 | 6 次內可行 % | 平均生成次數 | 長度差分布 |
|---|---|---|---|---|---|---|---|---|---|---|
| g2（新夾取規則） | under | 20 | 6 | 14 | 2 | 14.3 | 14 | 100.0 | 1.86 | {0: 14} |
| g2（新夾取規則） | free | 40 | 6 | 34 | 32 | 94.1 | 34 | 100.0 | 1.12 | {0: 34} |
| g2（新夾取規則） | ALL | 60 | 12 | 48 | 34 | 70.8 | 48 | 100.0 | 1.33 | {0: 48} |
| 上一版 geo_ex2_plain | under | 20 | 6 | 14 | 2 | 14.3 | 13 | 92.9 | 2.14 | {0: 13} |
| 上一版 geo_ex2_plain | free | 40 | 9 | 31 | 28 | 90.3 | 30 | 96.8 | 1.29 | {0: 30} |
| 上一版 geo_ex2_plain | ALL | 60 | 15 | 45 | 30 | 66.7 | 43 | 95.6 | 1.56 | {0: 43} |

- g2 不可行輪次原因：clear 14、not_hold_target 2（共 64 輪）；第 1 輪不可行：(under, clear) 12、(free, clear) 2；raw 含 `\_` 0/64。上一版的 in_the_way 6 輪（0006 O1、0012 O0）消失。
- 送 LLM 的 48 題 **6 次內全部可行、長度皆最短**；無解 12 題即「照實記錄的限制」表（插板 ×6、水壺、足球、大夾子、扳手、叉子、餅乾盒）。
- 合計：oracle 參考側 194 次 / MoveIt 18919；LLM 側 64 / 7021（上一版 186 / 31925、60 / 14121）。Σt_total = 60 題合計約 1448 s。
- 耗時與 MoveIt 檢查次數不成正比（例：0008 O0 BFS 636 次檢查 112.7 s；0005 O0 BFS 2724 次 54.6 s），原因【未查】。

### 逐題規劃次數與耗時（全部 60 題）
| 場景 | 目標 | GT 名 | 層 | 無解 | 最短 | 第一輪可行 | 6 次內可行 | 生成次數 | oracle 參考側 | MoveIt 參考側 | oracle LLM 側 | MoveIt LLM 側 | t_unsolvable s | t_bfs s | Σt_gen s | Σt_check s | t_total s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0001 | O0 | 008_pudding_box | under | 否 | 3 | 否 | 是 | 2 | 6 | 470 | 2 | 84 | 3.0 | 23.9 | 4.0 | 9.4 | 40.3 |
| 0001 | O1 | 004_sugar_box | free | 否 | 1 | 是 | 是 | 1 | 3 | 207 | 1 | 28 | 6.7 | 10.8 | 1.7 | 7.2 | 26.3 |
| 0001 | O2 | 065-a_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 330 | 1 | 151 | 3.2 | 10.7 | 1.6 | 3.7 | 19.2 |
| 0002 | O0 | 008_pudding_box | under | 否 | 3 | 否 | 是 | 2 | 6 | 618 | 2 | 199 | 2.8 | 13.8 | 4.0 | 5.6 | 26.2 |
| 0002 | O1 | 065-e_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 282 | 1 | 143 | 1.2 | 6.1 | 1.6 | 3.7 | 12.6 |
| 0002 | O2 | 077_rubiks_cube | free | 否 | 1 | 是 | 是 | 1 | 3 | 363 | 1 | 110 | 2.2 | 6.0 | 1.6 | 2.7 | 12.5 |
| 0003 | O0 | 002_master_chef_can | under | 否 | 3 | 否 | 是 | 2 | 5 | 497 | 2 | 472 | 2.4 | 16.5 | 3.9 | 16.1 | 38.9 |
| 0003 | O1 | 038_padlock | free | 否 | 1 | 是 | 是 | 1 | 3 | 477 | 1 | 447 | 1.4 | 14.5 | 1.6 | 14.3 | 31.9 |
| 0003 | O2 | 019_pitcher_base | free | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.1 |
| 0004 | O0 | 002_master_chef_can | under | 否 | 3 | 否 | 是 | 2 | 5 | 161 | 2 | 134 | 3.3 | 9.8 | 3.9 | 9.3 | 26.3 |
| 0004 | O1 | 065-c_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 137 | 1 | 107 | 4.2 | 6.8 | 1.7 | 6.5 | 19.2 |
| 0004 | O2 | 042_adjustable_wrench | free | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.1 |
| 0005 | O0 | 007_tuna_fish_can | under | 否 | 3 | 是 | 是 | 1 | 6 | 2724 | 2 | 246 | 3.2 | 54.6 | 2.7 | 6.4 | 66.9 |
| 0005 | O1 | 065-a_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 1302 | 1 | 155 | 1.4 | 28.0 | 1.9 | 3.9 | 35.2 |
| 0005 | O2 | 038_padlock | free | 否 | 1 | 是 | 是 | 1 | 3 | 2387 | 1 | 1116 | 22.3 | 28.1 | 1.8 | 24.4 | 76.7 |
| 0006 | O0 | 071_nine_hole_peg_test | under | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 1.0 | 0.0 | 0.0 | 0.0 | 1.0 |
| 0006 | O1 | 009_gelatin_box | free | 否 | 1 | 是 | 是 | 1 | 3 | 124 | 1 | 96 | 1.5 | 4.3 | 1.8 | 3.9 | 11.5 |
| 0006 | O2 | 030_fork | free | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.1 |
| 0007 | O0 | 071_nine_hole_peg_test | under | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 1.2 | 0.0 | 0.0 | 0.0 | 1.2 |
| 0007 | O1 | 065-g_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 162 | 1 | 102 | 3.0 | 8.3 | 1.8 | 5.6 | 18.8 |
| 0007 | O2 | 006_mustard_bottle | free | 否 | 1 | 是 | 是 | 1 | 3 | 162 | 1 | 30 | 2.3 | 8.2 | 1.8 | 2.8 | 15.1 |
| 0008 | O0 | 036_wood_block | under | 否 | 3 | 是 | 是 | 1 | 6 | 636 | 2 | 177 | 2.5 | 112.7 | 2.7 | 39.4 | 157.3 |
| 0008 | O1 | 065-a_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 323 | 1 | 151 | 1.4 | 62.8 | 1.9 | 34.1 | 100.2 |
| 0008 | O2 | 015_peach | free | 否 | 1 | 是 | 是 | 1 | 3 | 433 | 1 | 141 | 31.6 | 68.4 | 1.8 | 34.3 | 136.0 |
| 0009 | O0 | 008_pudding_box | under | 否 | 3 | 否 | 是 | 2 | 5 | 220 | 2 | 164 | 3.0 | 8.6 | 4.4 | 7.9 | 23.8 |
| 0009 | O1 | 061_foam_brick | free | 否 | 1 | 是 | 是 | 1 | 3 | 138 | 1 | 108 | 1.5 | 5.4 | 1.9 | 5.2 | 14.0 |
| 0009 | O2 | 053_mini_soccer_ball | free | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 0.3 | 0.0 | 0.0 | 0.0 | 0.3 |
| 0010 | O0 | 071_nine_hole_peg_test | under | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 1.1 | 0.0 | 0.0 | 0.0 | 1.1 |
| 0010 | O1 | 025_mug | free | 否 | 1 | 是 | 是 | 1 | 3 | 229 | 1 | 58 | 1.5 | 12.0 | 1.9 | 3.5 | 18.8 |
| 0010 | O2 | 011_banana | free | 否 | 1 | 是 | 是 | 1 | 3 | 348 | 1 | 145 | 7.6 | 11.5 | 1.8 | 8.5 | 29.4 |
| 0011 | O0 | 026_sponge | under | 否 | 3 | 否 | 是 | 2 | 6 | 566 | 2 | 175 | 4.9 | 18.0 | 4.4 | 5.7 | 33.0 |
| 0011 | O1 | 004_sugar_box | free | 否 | 1 | 是 | 是 | 1 | 3 | 170 | 1 | 31 | 1.4 | 7.3 | 1.9 | 2.0 | 12.6 |
| 0011 | O2 | 065-c_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 247 | 1 | 108 | 5.1 | 7.2 | 1.8 | 5.5 | 19.6 |
| 0012 | O0 | 008_pudding_box | under | 否 | 3 | 否 | 是 | 2 | 6 | 506 | 2 | 117 | 3.0 | 14.5 | 4.4 | 4.8 | 26.7 |
| 0012 | O1 | 065-h_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 224 | 1 | 61 | 1.3 | 6.3 | 1.9 | 2.7 | 12.2 |
| 0012 | O2 | 065-f_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 333 | 1 | 136 | 3.3 | 6.4 | 1.8 | 3.9 | 15.4 |
| 0013 | O0 | 008_pudding_box | under | 否 | 3 | 否 | 是 | 2 | 6 | 370 | 2 | 155 | 4.4 | 15.1 | 4.4 | 7.9 | 31.8 |
| 0013 | O1 | 007_tuna_fish_can | free | 否 | 1 | 否 | 是 | 3 | 3 | 122 | 2 | 155 | 2.2 | 6.0 | 7.1 | 7.8 | 23.1 |
| 0013 | O2 | 021_bleach_cleanser | free | 否 | 1 | 是 | 是 | 1 | 3 | 123 | 1 | 30 | 1.8 | 5.9 | 1.8 | 2.1 | 11.6 |
| 0014 | O0 | 071_nine_hole_peg_test | under | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 1.1 | 0.0 | 0.0 | 0.0 | 1.1 |
| 0014 | O1 | 065-j_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 114 | 1 | 88 | 1.4 | 4.2 | 1.9 | 4.2 | 11.6 |
| 0014 | O2 | 052_extra_large_clamp | free | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.1 |
| 0015 | O0 | 008_pudding_box | under | 否 | 3 | 否 | 是 | 2 | 5 | 137 | 2 | 81 | 2.8 | 16.5 | 4.4 | 4.3 | 27.9 |
| 0015 | O1 | 002_master_chef_can | free | 否 | 1 | 是 | 是 | 1 | 3 | 50 | 1 | 25 | 1.7 | 8.3 | 1.8 | 2.3 | 14.0 |
| 0015 | O2 | 003_cracker_box | free | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 6.0 | 0.0 | 0.0 | 0.0 | 6.0 |
| 0016 | O0 | 009_gelatin_box | under | 否 | 3 | 否 | 是 | 2 | 6 | 664 | 2 | 237 | 3.9 | 17.2 | 4.3 | 7.5 | 32.9 |
| 0016 | O1 | 065-e_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 261 | 1 | 137 | 1.3 | 7.2 | 1.9 | 4.4 | 14.8 |
| 0016 | O2 | 065-h_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 327 | 1 | 95 | 2.7 | 7.3 | 1.8 | 3.1 | 14.8 |
| 0017 | O0 | 071_nine_hole_peg_test | under | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 1.1 | 0.0 | 0.0 | 0.0 | 1.1 |
| 0017 | O1 | 065-h_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 180 | 1 | 97 | 1.5 | 6.6 | 1.9 | 3.8 | 13.8 |
| 0017 | O2 | 025_mug | free | 否 | 1 | 是 | 是 | 1 | 3 | 209 | 1 | 56 | 2.4 | 6.5 | 1.8 | 3.0 | 13.7 |
| 0018 | O0 | 005_tomato_soup_can | under | 否 | 3 | 否 | 是 | 2 | 6 | 412 | 2 | 180 | 2.8 | 13.6 | 4.4 | 6.2 | 27.1 |
| 0018 | O1 | 065-a_cups | free | 否 | 1 | 是 | 是 | 1 | 3 | 208 | 1 | 151 | 1.3 | 6.2 | 1.9 | 4.4 | 13.8 |
| 0018 | O2 | 036_wood_block | free | 否 | 1 | 是 | 是 | 1 | 3 | 203 | 1 | 26 | 1.5 | 6.4 | 1.8 | 1.9 | 11.6 |
| 0019 | O0 | 071_nine_hole_peg_test | under | 是 | — | — | — | 0 | 1 | 0 | 0 | 0 | 1.1 | 0.0 | 0.0 | 0.0 | 1.1 |
| 0019 | O1 | 025_mug | free | 否 | 1 | 是 | 是 | 1 | 3 | 140 | 1 | 58 | 1.4 | 5.3 | 1.9 | 2.8 | 11.5 |
| 0019 | O2 | 008_pudding_box | free | 否 | 1 | 是 | 是 | 1 | 3 | 170 | 1 | 56 | 2.1 | 5.3 | 1.8 | 2.6 | 11.8 |
| 0020 | O0 | 002_master_chef_can | under | 否 | 3 | 否 | 是 | 2 | 6 | 228 | 2 | 88 | 3.7 | 17.1 | 4.4 | 8.6 | 33.8 |
| 0020 | O1 | 007_tuna_fish_can | free | 否 | 1 | 否 | 是 | 3 | 3 | 114 | 2 | 88 | 2.9 | 7.2 | 7.1 | 8.4 | 25.7 |
| 0020 | O2 | 054_softball | free | 否 | 1 | 是 | 是 | 1 | 3 | 111 | 1 | 26 | 2.0 | 7.0 | 1.8 | 2.5 | 13.2 |

| 群 | 題數 | 生成次數 平均 / 最大 | oracle 參考側 平均 / 最大 | MoveIt 參考側 平均 / 最大 | oracle LLM 側 平均 / 最大 | MoveIt LLM 側 平均 / 最大 | t_unsolvable s 平均 / 最大 | t_bfs s 平均 / 最大 | Σt_gen s 平均 / 最大 | Σt_check s 平均 / 最大 | t_total s 平均 / 最大 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 無解 | 12 | 0.00 / 0.0 | 1.00 / 1.0 | 0.00 / 0.0 | 0.00 / 0.0 | 0.00 / 0.0 | 1.09 / 6.0 | 0.00 / 0.0 | 0.00 / 0.0 | 0.00 / 0.0 | 1.09 / 6.0 |
| under | 14 | 1.86 / 2.0 | 5.71 / 6.0 | 586.36 / 2724.0 | 2.00 / 2.0 | 179.21 / 472.0 | 3.25 / 4.9 | 25.13 / 112.7 | 4.02 / 4.4 | 9.94 / 39.4 | 42.37 / 157.3 |
| free | 34 | 1.12 / 3.0 | 3.00 / 3.0 | 315.00 / 2387.0 | 1.06 / 2.0 | 132.71 / 1116.0 | 3.84 / 31.6 | 12.01 / 68.4 | 2.10 / 7.1 | 6.80 / 34.3 | 24.77 / 136.0 |
| 送 LLM 全部 | 48 | 1.33 / 3.0 | 3.79 / 6.0 | 394.15 / 2724.0 | 1.33 / 2.0 | 146.27 / 1116.0 | 3.67 / 31.6 | 15.84 / 112.7 | 2.66 / 7.1 | 7.72 / 39.4 | 29.90 / 157.3 |
| ALL | 60 | 1.07 / 3.0 | 3.23 / 6.0 | 315.32 / 2724.0 | 1.07 / 2.0 | 117.02 / 1116.0 | 3.15 / 31.6 | 12.67 / 112.7 | 2.13 / 7.1 | 6.18 / 39.4 | 24.14 / 157.3 |

## g3：刪除規劃前無解判定與 BFS，失敗照實回報（2026-10-22，commit 6098361；使用者「單純任務規劃失敗照實回報」「BFS 整個拿掉」）
流程：每題直接迭代規劃（LLM 生成 → 檢查計畫（符號 + pick 時 MoveIt oracle）→ 回饋），最多 6 次生成；6 次皆不可行 → 「規劃失敗」並記最後計畫與回饋。
夾取規則同 g2（oracle：--closing-allow-target --closing-raise-support --entry-hull --clear-support）；prompt 同 a905e5d；範例文字讀自 g2 輸出（20 場一致），執行時不跑 BFS / oracle。
指令：scene0003 先單獨跑（確認失敗題照實記錄）→ 其餘 19 場。輸出：`data/eval/llm_label_plan_stkb3_geo_g3/<scene>/plans.json`。
分母 60 題，**排除項：無**。耗時 time.perf_counter 秒；t_total ＝ 該題迭代規劃全部時間（Σt_gen + Σt_check + tokenize 等）；模型載入不計入。

| 層 | 題數 | 第一輪可行 | 第一輪可行 % | 6 次內可行（規劃成功） | 成功 % | 規劃失敗 | 平均生成次數 |
|---|---|---|---|---|---|---|---|
| under | 20 | 2 | 10.0 | 14 | 70.0 | 6 | 3.10 |
| free | 40 | 32 | 80.0 | 34 | 85.0 | 6 | 1.85 |
| ALL | 60 | 34 | 56.7 | 48 | 80.0 | 12 | 2.27 |

- 不可行輪次原因：no_grasp 56、clear 30、not_hold_target 2（共 136 輪）；第 1 輪不可行：(under, clear) 18、(free, no_grasp) 6、(free, clear) 2。raw 含 `\_` 0。
- 每題成功與否和 g2 完全一致（60/60：g2 成功 48 ↔ g3 成功，g2 無解 12 ↔ g3 規劃失敗）。失敗 12 題皆為「照實記錄的限制」表中的物體；最後回饋都是「the motion planner found no collision-free grasp for O_x from the robot's position」。
- 成功 48 題：生成次數平均 1.33／最大 3，t_total 平均 10.9 s／最大 44.5 s；失敗 12 題：生成次數皆 6，t_total 平均 21.3 s／最大 32.8 s；60 題 Σt_total 778 s
- 0014 O0（九孔插板）最後一輪計畫為 pick O1 → place O1 → **pick O2** → done（拿錯目標），回饋仍是 pick(O2) 夾不起來。

| 群 | 題數 | 生成次數 平均 / 最大 | oracle 呼叫 平均 / 最大 | MoveIt 檢查 平均 / 最大 | Σt_gen s 平均 / 最大 | Σt_check s 平均 / 最大 | t_total s 平均 / 最大 |
|---|---|---|---|---|---|---|---|
| under | 20 | 3.10 / 6 | 2.10 / 4 | 150.40 / 472 | 7.28 / 15.2 | 9.43 / 41.8 | 16.72 / 44.5 |
| free | 40 | 1.85 / 6 | 1.30 / 3 | 131.90 / 1116 | 3.99 / 15.5 | 7.09 / 34.3 | 11.09 / 36.0 |
| ALL | 60 | 2.27 / 6 | 1.57 / 4 | 138.07 / 1116 | 5.09 / 15.5 | 7.87 / 41.8 | 12.96 / 44.5 |

### 逐題規劃次數與耗時（全部 60 題）
| 場景 | 目標 | GT 名 | 層 | 結果 | 第一輪可行 | 生成次數 | oracle 呼叫 | MoveIt 檢查 | Σt_gen s | Σt_check s | t_total s | g2 結果 | 最後回饋（失敗題） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0001 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | 2 | 84 | 4.7 | 11.8 | 16.4 | 成功 |  |
| 0001 | O1 | 004_sugar_box | free | 成功 | 是 | 1 | 1 | 28 | 1.9 | 8.2 | 10.2 | 成功 |  |
| 0001 | O2 | 065-a_cups | free | 成功 | 是 | 1 | 1 | 151 | 1.8 | 4.1 | 5.9 | 成功 |  |
| 0002 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | 2 | 199 | 4.4 | 7.1 | 11.5 | 成功 |  |
| 0002 | O1 | 065-e_cups | free | 成功 | 是 | 1 | 1 | 143 | 1.9 | 4.1 | 5.9 | 成功 |  |
| 0002 | O2 | 077_rubiks_cube | free | 成功 | 是 | 1 | 1 | 110 | 1.8 | 2.8 | 4.6 | 成功 |  |
| 0003 | O0 | 002_master_chef_can | under | 成功 | 否 | 2 | 2 | 472 | 4.1 | 17.0 | 21.2 | 成功 |  |
| 0003 | O1 | 038_padlock | free | 成功 | 是 | 1 | 1 | 447 | 1.7 | 14.9 | 16.6 | 成功 |  |
| 0003 | O2 | 019_pitcher_base | free | 失敗 | 否 | 6 | 3 | 447 | 15.5 | 17.3 | 32.8 | 無解 | step 3: pick(O2) fails: the motion planner found no collision-free grasp for O2 from the robot's position |
| 0004 | O0 | 002_master_chef_can | under | 成功 | 否 | 2 | 2 | 134 | 4.3 | 11.0 | 15.4 | 成功 |  |
| 0004 | O1 | 065-c_cups | free | 成功 | 是 | 1 | 1 | 107 | 1.8 | 7.3 | 9.1 | 成功 |  |
| 0004 | O2 | 042_adjustable_wrench | free | 失敗 | 否 | 6 | 1 | 0 | 11.9 | 0.4 | 12.4 | 無解 | step 1: pick(O2) fails: the motion planner found no collision-free grasp for O2 from the robot's position |
| 0005 | O0 | 007_tuna_fish_can | under | 成功 | 是 | 1 | 2 | 246 | 2.7 | 7.3 | 10.0 | 成功 |  |
| 0005 | O1 | 065-a_cups | free | 成功 | 是 | 1 | 1 | 155 | 1.8 | 3.9 | 5.7 | 成功 |  |
| 0005 | O2 | 038_padlock | free | 成功 | 是 | 1 | 1 | 1116 | 1.8 | 24.3 | 26.0 | 成功 |  |
| 0006 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | 2 | 96 | 14.6 | 5.2 | 19.8 | 無解 | step 3: pick(O0) fails: the motion planner found no collision-free grasp for O0 from the robot's position |
| 0006 | O1 | 009_gelatin_box | free | 成功 | 是 | 1 | 1 | 96 | 1.7 | 4.0 | 5.8 | 成功 |  |
| 0006 | O2 | 030_fork | free | 失敗 | 否 | 6 | 3 | 96 | 15.1 | 4.8 | 19.9 | 無解 | step 3: pick(O2) fails: the motion planner found no collision-free grasp for O2 from the robot's position |
| 0007 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | 2 | 102 | 14.5 | 6.9 | 21.4 | 無解 | step 3: pick(O0) fails: the motion planner found no collision-free grasp for O0 from the robot's position |
| 0007 | O1 | 065-g_cups | free | 成功 | 是 | 1 | 1 | 102 | 1.8 | 5.7 | 7.6 | 成功 |  |
| 0007 | O2 | 006_mustard_bottle | free | 成功 | 是 | 1 | 1 | 30 | 1.7 | 2.8 | 4.6 | 成功 |  |
| 0008 | O0 | 036_wood_block | under | 成功 | 是 | 1 | 2 | 177 | 2.6 | 41.8 | 44.5 | 成功 |  |
| 0008 | O1 | 065-a_cups | free | 成功 | 是 | 1 | 1 | 151 | 1.9 | 34.0 | 35.9 | 成功 |  |
| 0008 | O2 | 015_peach | free | 成功 | 是 | 1 | 1 | 141 | 1.7 | 34.3 | 36.0 | 成功 |  |
| 0009 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | 2 | 164 | 4.4 | 9.1 | 13.5 | 成功 |  |
| 0009 | O1 | 061_foam_brick | free | 成功 | 是 | 1 | 1 | 108 | 1.9 | 5.2 | 7.1 | 成功 |  |
| 0009 | O2 | 053_mini_soccer_ball | free | 失敗 | 否 | 6 | 3 | 108 | 15.1 | 6.3 | 21.5 | 無解 | step 3: pick(O2) fails: the motion planner found no collision-free grasp for O2 from the robot's position |
| 0010 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | 2 | 58 | 14.6 | 4.8 | 19.4 | 無解 | step 3: pick(O0) fails: the motion planner found no collision-free grasp for O0 from the robot's position |
| 0010 | O1 | 025_mug | free | 成功 | 是 | 1 | 1 | 58 | 1.9 | 3.5 | 5.4 | 成功 |  |
| 0010 | O2 | 011_banana | free | 成功 | 是 | 1 | 1 | 145 | 1.8 | 8.6 | 10.4 | 成功 |  |
| 0011 | O0 | 026_sponge | under | 成功 | 否 | 2 | 2 | 175 | 4.4 | 6.9 | 11.3 | 成功 |  |
| 0011 | O1 | 004_sugar_box | free | 成功 | 是 | 1 | 1 | 31 | 1.9 | 1.9 | 3.8 | 成功 |  |
| 0011 | O2 | 065-c_cups | free | 成功 | 是 | 1 | 1 | 108 | 1.8 | 5.5 | 7.3 | 成功 |  |
| 0012 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | 2 | 117 | 4.4 | 5.8 | 10.2 | 成功 |  |
| 0012 | O1 | 065-h_cups | free | 成功 | 是 | 1 | 1 | 61 | 1.8 | 2.7 | 4.6 | 成功 |  |
| 0012 | O2 | 065-f_cups | free | 成功 | 是 | 1 | 1 | 136 | 1.8 | 3.8 | 5.6 | 成功 |  |
| 0013 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | 2 | 155 | 4.4 | 8.9 | 13.3 | 成功 |  |
| 0013 | O1 | 007_tuna_fish_can | free | 成功 | 否 | 3 | 2 | 155 | 7.1 | 7.8 | 14.9 | 成功 |  |
| 0013 | O2 | 021_bleach_cleanser | free | 成功 | 是 | 1 | 1 | 30 | 1.8 | 2.2 | 4.0 | 成功 |  |
| 0014 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | 4 | 88 | 15.2 | 5.9 | 21.2 | 無解 | step 3: pick(O2) fails: the motion planner found no collision-free grasp for O2 from the robot's position |
| 0014 | O1 | 065-j_cups | free | 成功 | 是 | 1 | 1 | 88 | 1.8 | 4.0 | 5.9 | 成功 |  |
| 0014 | O2 | 052_extra_large_clamp | free | 失敗 | 否 | 6 | 3 | 88 | 15.2 | 4.7 | 19.8 | 無解 | step 3: pick(O2) fails: the motion planner found no collision-free grasp for O2 from the robot's position |
| 0015 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | 2 | 81 | 4.3 | 5.1 | 9.4 | 成功 |  |
| 0015 | O1 | 002_master_chef_can | free | 成功 | 是 | 1 | 1 | 25 | 1.8 | 2.2 | 3.9 | 成功 |  |
| 0015 | O2 | 003_cracker_box | free | 失敗 | 否 | 6 | 3 | 25 | 15.1 | 14.7 | 29.8 | 無解 | step 3: pick(O2) fails: the motion planner found no collision-free grasp for O2 from the robot's position |
| 0016 | O0 | 009_gelatin_box | under | 成功 | 否 | 2 | 2 | 237 | 4.3 | 8.5 | 12.8 | 成功 |  |
| 0016 | O1 | 065-e_cups | free | 成功 | 是 | 1 | 1 | 137 | 1.9 | 4.5 | 6.3 | 成功 |  |
| 0016 | O2 | 065-h_cups | free | 成功 | 是 | 1 | 1 | 95 | 1.7 | 3.1 | 4.9 | 成功 |  |
| 0017 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | 2 | 97 | 14.4 | 5.0 | 19.5 | 無解 | step 3: pick(O0) fails: the motion planner found no collision-free grasp for O0 from the robot's position |
| 0017 | O1 | 065-h_cups | free | 成功 | 是 | 1 | 1 | 97 | 1.9 | 3.8 | 5.7 | 成功 |  |
| 0017 | O2 | 025_mug | free | 成功 | 是 | 1 | 1 | 56 | 1.8 | 3.0 | 4.8 | 成功 |  |
| 0018 | O0 | 005_tomato_soup_can | under | 成功 | 否 | 2 | 2 | 180 | 4.4 | 7.3 | 11.6 | 成功 |  |
| 0018 | O1 | 065-a_cups | free | 成功 | 是 | 1 | 1 | 151 | 1.8 | 4.4 | 6.2 | 成功 |  |
| 0018 | O2 | 036_wood_block | free | 成功 | 是 | 1 | 1 | 26 | 1.8 | 2.1 | 3.9 | 成功 |  |
| 0019 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | 2 | 58 | 14.6 | 4.0 | 18.6 | 無解 | step 3: pick(O0) fails: the motion planner found no collision-free grasp for O0 from the robot's position |
| 0019 | O1 | 025_mug | free | 成功 | 是 | 1 | 1 | 58 | 1.8 | 2.9 | 4.7 | 成功 |  |
| 0019 | O2 | 008_pudding_box | free | 成功 | 是 | 1 | 1 | 56 | 1.8 | 2.6 | 4.4 | 成功 |  |
| 0020 | O0 | 002_master_chef_can | under | 成功 | 否 | 2 | 2 | 88 | 4.4 | 9.0 | 13.4 | 成功 |  |
| 0020 | O1 | 007_tuna_fish_can | free | 成功 | 否 | 3 | 2 | 88 | 7.1 | 8.4 | 15.5 | 成功 |  |
| 0020 | O2 | 054_softball | free | 成功 | 是 | 1 | 1 | 26 | 1.7 | 2.5 | 4.2 | 成功 |  |
