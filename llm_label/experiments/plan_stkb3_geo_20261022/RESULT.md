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
| D7 | 「只能」規定（2026-10-23 加，commit e12d7b6；g4） | 無（Wake et al. 2023 arXiv 2304.03893 Fig. 5 有同型句） | HEADER 末「Only the actions pick, place and done will be used. / Only object IDs listed in the 3D Scene Graph will be used as targets. / Output only the JSON object, with nothing before or after it.」 | 可選（依 Wake et al.） |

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

## 擴充：更多物體的場景 stkb4 / stkb5 / stkb6（g3 流程，2026-10-22/23；commit f768ed2 + global 修正）
場景選法（使用者確認）：每組每種堆疊結構取編號最前 5 場——stkb4 0001–0005（1 對疊放）、0200–0204（2 對）；stkb5 0001–0005、0189–0193；
stkb6 0001–0005、0175–0179、0363–0367（3 對）。全部只疊一層、各對疊在不同底座（已查 relations.json）。
場景圖：`llm_label/build_perview_sg.py`（不改）新產生 35 場至 `data/eval/llm_label_sg_perview/`，節點數與 on 數與規格一致。
規劃：`plan_llava_geo.py --out-root llm_label_plan_stkb{4,5,6}_geo_g3`；流程、prompt、範例（stkb3 0021，3 物體）、夾取規則皆同 stkb3 g3。先跑 stkb4_scene0001 檢查（場景圖、網格、oracle 正常）。
分母 180 題（stkb4 40、stkb5 50、stkb6 90），**排除項：無**。

| 組 | 層 | 題數 | 第一輪可行 | 第一輪可行 % | 規劃成功（6 次內） | 成功 % | 規劃失敗 | 平均生成次數 |
|---|---|---|---|---|---|---|---|---|
| stkb3（對照，上節） | ALL | 60 | 34 | 56.7 | 48 | 80.0 | 12 | 2.27 |
| stkb4 | under | 15 | 0 | 0.0 | 12 | 80.0 | 3 | 2.80 |
| stkb4 | free | 25 | 15 | 60.0 | 16 | 64.0 | 9 | 2.88 |
| stkb4 | ALL | 40 | 15 | 37.5 | 28 | 70.0 | 12 | 2.85 |
| stkb5 | under | 15 | 0 | 0.0 | 10 | 66.7 | 5 | 3.40 |
| stkb5 | free | 35 | 20 | 57.1 | 25 | 71.4 | 10 | 2.57 |
| stkb5 | ALL | 50 | 20 | 40.0 | 35 | 70.0 | 15 | 2.82 |
| stkb6 | under | 30 | 0 | 0.0 | 21 | 70.0 | 9 | 3.47 |
| stkb6 | free | 60 | 13 | 21.7 | 46 | 76.7 | 14 | 2.72 |
| stkb6 | ALL | 90 | 13 | 14.4 | 67 | 74.4 | 23 | 2.97 |

不可行輪次原因：
- stkb4（114 輪）：no_grasp 30、clear 26、done_position 12、format 6、in_the_way 6、gripper_empty 4、not_hold_target 2
- stkb5（141 輪）：JSON 40、no_grasp 34、clear 25、not_hold_target 4、in_the_way 3
- stkb6（267 輪）：JSON 71、no_grasp 58、clear 40、done_position 20、not_hold_target 8、format 3
- raw 含 `\_`：0（三組）。

規劃次數與耗時（平均 / 最大；秒）：
| 組 | 層 | 題數 | 生成次數 | oracle 呼叫 | MoveIt 檢查 | Σt_gen | Σt_check | t_total |
|---|---|---|---|---|---|---|---|---|
| stkb4 | under | 15 | 2.80 / 6 | 2.00 / 3 | 186.67 / 600 | 5.92 / 14.9 | 9.96 / 22.3 | 15.88 / 34.2 |
| stkb4 | free | 25 | 2.88 / 6 | 1.40 / 5 | 126.20 / 500 | 6.10 / 17.6 | 5.52 / 18.1 | 11.62 / 34.0 |
| stkb4 | ALL | 40 | 2.85 / 6 | 1.62 / 5 | 148.88 / 600 | 6.03 / 17.6 | 7.18 / 22.3 | 13.22 / 34.2 |
| stkb5 | under | 15 | 3.40 / 6 | 2.13 / 4 | 232.40 / 689 | 8.48 / 14.5 | 27.22 / 100.6 | 35.71 / 107.8 |
| stkb5 | free | 35 | 2.57 / 6 | 1.60 / 8 | 239.80 / 1446 | 5.46 / 14.8 | 23.65 / 127.1 | 29.11 / 134.8 |
| stkb5 | ALL | 50 | 2.82 / 6 | 1.76 / 8 | 237.58 / 1446 | 6.36 / 14.8 | 24.72 / 127.1 | 31.09 / 134.8 |
| stkb6 | under | 30 | 3.47 / 6 | 2.07 / 3 | 157.77 / 312 | 9.80 / 19.3 | 11.20 / 36.3 | 21.01 / 40.6 |
| stkb6 | free | 60 | 2.72 / 6 | 1.33 / 9 | 164.33 / 1178 | 7.93 / 22.3 | 11.67 / 62.2 | 19.61 / 77.1 |
| stkb6 | ALL | 90 | 2.97 / 6 | 1.58 / 9 | 162.14 / 1178 | 8.55 / 22.3 | 11.51 / 62.2 | 20.07 / 77.1 |

### 失敗 50 題的分類（依該題各輪中「目標的 pick 有沒有送到 oracle、結果為何」；資料：plans.json 的 oracle_llm）
| 組 | 失敗 | 目標 pick 送過 oracle 且皆不可夾 | 目標 pick 從未送到 oracle（LLM 計畫沒走到） | 目標曾可夾但最後仍失敗 |
|---|---|---|---|---|
| stkb4 | 12 | 8 | 3 | 1 |
| stkb5 | 15 | 10 | 5 | 0 |
| stkb6 | 23 | 15 | 6 | 2 |
| 合計 | 50 | 33 | 14 | 3 |

- 「從未送到 oracle」與「曾可夾仍失敗」共 17 題屬 LLM 端：
  - **重述題目（JSON）**：第 1 輪輸出先重抄「Instruction: … 3D Scene Graph: {…}」，解析取到場景圖物件（無 plan）→「no non-empty JSON list」；之後輪寫「the feedback says the plan is empty」，有的整題 6 輪皆如此（stkb5 0189/0190/0191/0192/0193 O3、stkb6 0366 O3/O5）。
  - **done 位置錯（done_position）**：例 stkb4 0200 O3（O3 在 O2 上）：chain_of_thought「O3 is ontop_of O2 -> pick O2 … -> pick O3 … -> done」，計畫 [pick O2, done, pick O3, done]，6 輪相同。
  - **方向讀反**：第二對疊放（O3 on O2）時，目標 O3 在上層卻寫成先拿 O2（同 stkb3 0013/0020 現象）；回饋 clear 後改成 pick O3 → place O3 → pick O2，done 時拿的不是目標（not_hold_target），如 stkb6 0179 O3、0363 O3。
- 「送過 oracle 且皆不可夾」33 題：多為限制表物體（插板、水壺、足球、大夾子、叉子），另有本次新出現的盤子、碗、刀、大麥克筆、湯匙；個別原因（寬度／扁平／IK）**未逐一診斷**。
- **幾何阻擋回饋第一次出現**（in_the_way 9 輪）：stkb4 0201 pick(O1) 回饋「O0, O3 is in the way of O1」（O3 為旁邊物體），O0、O1 兩題 LLM 6 輪都只在 clear 與此回饋間交替、未嘗試搬 O3，失敗；stkb5 0003 pick(O3) 回饋「O1 is in the way of O3」，失敗。這些情況是否有解（搬開擋路物後可夾）**未驗證**。
- 範例只有 3 物體、1 對疊放；測試題 4–6 物體、最多 3 對疊放。

### 逐題規劃次數與耗時（全部 180 題）

#### stkb4 逐題（10 場）
| 場景 | 目標 | GT 名 | 層 | 結果 | 第一輪可行 | 生成次數 | 各輪結果 | 目標的 pick 是否送過 oracle / 結果 | oracle 呼叫 | MoveIt 檢查 | Σt_gen s | Σt_check s | t_total s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0001 | O0 | 003_cracker_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 173 | 4.1 | 7.4 | 11.6 |
| 0001 | O1 | 065-b_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 144 | 1.7 | 4.3 | 6.0 |
| 0001 | O2 | 051_large_clamp | free | 失敗 | 否 | 6 | no_grasp、format、no_grasp、format、no_grasp、format | 不可夾 | 1 | 0 | 11.5 | 0.6 | 12.1 |
| 0001 | O3 | 021_bleach_cleanser | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 30 | 1.6 | 2.1 | 3.7 |
| 0002 | O0 | 009_gelatin_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 244 | 4.4 | 14.3 | 18.7 |
| 0002 | O1 | 065-b_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 144 | 1.6 | 7.8 | 9.4 |
| 0002 | O2 | 016_pear | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 137 | 1.6 | 7.9 | 9.4 |
| 0002 | O3 | 019_pitcher_base | free | 失敗 | 否 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 不可夾 | 5 | 281 | 13.5 | 17.9 | 31.4 |
| 0003 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 200 | 3.8 | 7.5 | 11.3 |
| 0003 | O1 | 065-b_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 144 | 1.6 | 4.0 | 5.6 |
| 0003 | O2 | 029_plate | free | 失敗 | 否 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 不可夾 | 3 | 144 | 13.5 | 4.7 | 18.2 |
| 0003 | O3 | 024_bowl | free | 失敗 | 否 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 不可夾 | 5 | 144 | 17.6 | 5.7 | 23.3 |
| 0004 | O0 | 009_gelatin_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 244 | 3.8 | 7.7 | 11.5 |
| 0004 | O1 | 077_rubiks_cube | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 144 | 1.7 | 3.9 | 5.6 |
| 0004 | O2 | 043_phillips_screwdriver | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 162 | 1.6 | 4.7 | 6.3 |
| 0004 | O3 | 033_spatula | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 97 | 1.6 | 2.8 | 4.3 |
| 0005 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 202 | 3.8 | 6.7 | 10.6 |
| 0005 | O1 | 061_foam_brick | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 146 | 1.7 | 3.7 | 5.3 |
| 0005 | O2 | 065-i_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 91 | 1.6 | 2.8 | 4.4 |
| 0005 | O3 | 040_large_marker | free | 失敗 | 否 | 6 | no_grasp、format、no_grasp、format、no_grasp、format | 不可夾 | 1 | 164 | 11.4 | 3.3 | 14.7 |
| 0200 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 84 | 3.8 | 5.8 | 9.6 |
| 0200 | O1 | 036_wood_block | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 28 | 1.6 | 2.6 | 4.1 |
| 0200 | O2 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 3 | 174 | 13.5 | 6.4 | 19.9 |
| 0200 | O3 | 010_potted_meat_can | free | 失敗 | 否 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 未送 | 0 | 0 | 13.1 | 0.0 | 13.1 |
| 0201 | O0 | 008_pudding_box | under | 失敗 | 否 | 6 | clear、in_the_way、clear、in_the_way、clear、in_the_way | 未送 | 1 | 113 | 14.9 | 19.3 | 34.2 |
| 0201 | O1 | 010_potted_meat_can | free | 失敗 | 否 | 6 | clear、in_the_way、clear、in_the_way、clear、in_the_way | 不可夾 | 1 | 113 | 15.8 | 18.1 | 34.0 |
| 0201 | O2 | 036_wood_block | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 117 | 3.8 | 5.5 | 9.4 |
| 0201 | O3 | 007_tuna_fish_can | free | 失敗 | 否 | 6 | clear、not_hold_target、gripper_empty、gripper_empty、gripper_empty、gripper_empty | 可夾 | 2 | 117 | 12.7 | 5.6 | 18.3 |
| 0202 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 81 | 3.8 | 5.2 | 9.0 |
| 0202 | O1 | 002_master_chef_can | free | 成功 | 否 | 3 | clear、not_hold_target、OK | 可夾 | 2 | 81 | 6.3 | 4.2 | 10.5 |
| 0202 | O2 | 036_wood_block | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 134 | 3.8 | 16.1 | 19.9 |
| 0202 | O3 | 065-c_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 106 | 1.6 | 13.5 | 15.1 |
| 0203 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 194 | 3.8 | 7.2 | 11.1 |
| 0203 | O1 | 065-f_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 138 | 1.6 | 4.0 | 5.6 |
| 0203 | O2 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 2 | 100 | 13.6 | 4.3 | 17.8 |
| 0203 | O3 | 065-g_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 100 | 1.5 | 3.9 | 5.4 |
| 0204 | O0 | 009_gelatin_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 600 | 3.9 | 13.7 | 17.6 |
| 0204 | O1 | 038_padlock | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 500 | 1.6 | 10.1 | 11.7 |
| 0204 | O2 | 005_tomato_soup_can | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 140 | 3.8 | 22.3 | 26.1 |
| 0204 | O3 | 065-a_cups | free | 失敗 | 否 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 未送 | 0 | 0 | 13.0 | 0.0 | 13.0 |

#### stkb5 逐題（10 場）
| 場景 | 目標 | GT 名 | 層 | 結果 | 第一輪可行 | 生成次數 | 各輪結果 | 目標的 pick 是否送過 oracle / 結果 | oracle 呼叫 | MoveIt 檢查 | Σt_gen s | Σt_check s | t_total s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0001 | O0 | 026_sponge | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 551 | 4.0 | 21.3 | 25.3 |
| 0001 | O1 | 038_padlock | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 403 | 1.6 | 13.9 | 15.6 |
| 0001 | O2 | 065-c_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 112 | 1.6 | 16.1 | 17.7 |
| 0001 | O3 | 032_knife | free | 失敗 | 否 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 不可夾 | 8 | 1298 | 14.8 | 50.3 | 65.2 |
| 0001 | O4 | 053_mini_soccer_ball | free | 失敗 | 否 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、clear、not_hold_target | 不可夾 | 7 | 1446 | 13.4 | 55.9 | 69.3 |
| 0002 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 2 | 689 | 12.9 | 17.3 | 30.2 |
| 0002 | O1 | 050_medium_clamp | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 689 | 1.6 | 15.4 | 17.0 |
| 0002 | O2 | 006_mustard_bottle | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 30 | 1.6 | 2.0 | 3.6 |
| 0002 | O3 | 029_plate | free | 失敗 | 否 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、clear、no_grasp | 不可夾 | 8 | 777 | 13.5 | 23.7 | 37.2 |
| 0002 | O4 | 025_mug | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 58 | 1.6 | 4.3 | 5.8 |
| 0003 | O0 | 002_master_chef_can | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 221 | 3.9 | 42.6 | 46.4 |
| 0003 | O1 | 077_rubiks_cube | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 192 | 1.7 | 33.0 | 34.7 |
| 0003 | O2 | 055_baseball | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 98 | 1.6 | 20.9 | 22.5 |
| 0003 | O3 | 040_large_marker | free | 失敗 | 否 | 6 | in_the_way、no_grasp、in_the_way、no_grasp、in_the_way、no_grasp | 不可夾 | 3 | 552 | 13.4 | 89.9 | 103.3 |
| 0003 | O4 | 014_lemon | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 144 | 1.5 | 31.6 | 33.2 |
| 0004 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 2 | 181 | 12.9 | 8.9 | 21.8 |
| 0004 | O1 | 026_sponge | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 181 | 1.6 | 7.3 | 8.9 |
| 0004 | O2 | 061_foam_brick | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 102 | 5.4 | 8.9 | 14.4 |
| 0004 | O3 | 007_tuna_fish_can | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 91 | 5.5 | 3.4 | 8.9 |
| 0004 | O4 | 065-j_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 86 | 1.6 | 3.2 | 4.7 |
| 0005 | O0 | 002_master_chef_can | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 135 | 3.8 | 46.6 | 50.5 |
| 0005 | O1 | 065-c_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 110 | 1.6 | 34.8 | 36.5 |
| 0005 | O2 | 013_apple | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 130 | 1.6 | 38.7 | 40.3 |
| 0005 | O3 | 017_orange | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 136 | 1.6 | 47.1 | 48.7 |
| 0005 | O4 | 038_padlock | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 179 | 1.8 | 70.1 | 71.9 |
| 0189 | O0 | 036_wood_block | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 59 | 3.9 | 29.5 | 33.3 |
| 0189 | O1 | 005_tomato_soup_can | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 31 | 6.3 | 15.3 | 21.6 |
| 0189 | O2 | 009_gelatin_box | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 257 | 7.2 | 100.6 | 107.8 |
| 0189 | O3 | 065-a_cups | free | 失敗 | 否 | 6 | JSON、JSON、JSON、JSON、JSON、JSON | 未送 | 0 | 0 | 11.4 | 0.0 | 11.4 |
| 0189 | O4 | 057_racquetball | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 3 | 334 | 7.7 | 127.1 | 134.8 |
| 0190 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 81 | 4.4 | 6.5 | 10.9 |
| 0190 | O1 | 002_master_chef_can | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 25 | 1.9 | 2.5 | 4.3 |
| 0190 | O2 | 007_tuna_fish_can | under | 成功 | 否 | 3 | JSON、clear、OK | 可夾 | 2 | 241 | 9.0 | 8.3 | 17.4 |
| 0190 | O3 | 065-c_cups | free | 失敗 | 否 | 6 | JSON、JSON、JSON、JSON、JSON、JSON | 未送 | 0 | 0 | 11.4 | 0.0 | 11.4 |
| 0190 | O4 | 031_spoon | free | 失敗 | 否 | 6 | no_grasp、clear、not_hold_target、no_grasp、clear、not_hold_target | 不可夾 | 3 | 405 | 14.4 | 14.2 | 28.6 |
| 0191 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、not_hold_target、clear、no_grasp | 不可夾 | 4 | 311 | 14.5 | 15.6 | 30.1 |
| 0191 | O1 | 065-c_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 146 | 6.3 | 5.0 | 11.3 |
| 0191 | O2 | 036_wood_block | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 165 | 7.2 | 8.7 | 15.9 |
| 0191 | O3 | 065-d_cups | free | 失敗 | 否 | 6 | JSON、JSON、JSON、JSON、JSON、JSON | 未送 | 0 | 0 | 11.4 | 0.0 | 11.4 |
| 0191 | O4 | 003_cracker_box | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 29 | 1.8 | 2.1 | 3.8 |
| 0192 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 2 | 275 | 14.5 | 59.2 | 73.7 |
| 0192 | O1 | 050_medium_clamp | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 275 | 1.9 | 56.7 | 58.6 |
| 0192 | O2 | 002_master_chef_can | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 157 | 7.2 | 29.5 | 36.7 |
| 0192 | O3 | 065-f_cups | free | 失敗 | 否 | 6 | JSON、JSON、JSON、JSON、JSON、JSON | 未送 | 0 | 0 | 11.4 | 0.0 | 11.4 |
| 0192 | O4 | 016_pear | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 141 | 1.8 | 25.7 | 27.4 |
| 0193 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 2 | 107 | 14.5 | 6.7 | 21.2 |
| 0193 | O1 | 065-d_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 107 | 1.9 | 5.2 | 7.1 |
| 0193 | O2 | 002_master_chef_can | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 56 | 7.3 | 7.1 | 14.4 |
| 0193 | O3 | 005_tomato_soup_can | free | 失敗 | 否 | 6 | JSON、JSON、JSON、JSON、JSON、JSON | 未送 | 0 | 0 | 11.4 | 0.0 | 11.4 |
| 0193 | O4 | 065-j_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 86 | 1.8 | 3.3 | 5.1 |

#### stkb6 逐題（15 場）
| 場景 | 目標 | GT 名 | 層 | 結果 | 第一輪可行 | 生成次數 | 各輪結果 | 目標的 pick 是否送過 oracle / 結果 | oracle 呼叫 | MoveIt 檢查 | Σt_gen s | Σt_check s | t_total s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0001 | O0 | 077_rubiks_cube | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 261 | 4.5 | 11.0 | 15.5 |
| 0001 | O1 | 065-a_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 155 | 1.9 | 4.8 | 6.7 |
| 0001 | O2 | 030_fork | free | 失敗 | 否 | 6 | JSON、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 不可夾 | 2 | 155 | 19.4 | 5.4 | 24.8 |
| 0001 | O3 | 024_bowl | free | 失敗 | 否 | 6 | JSON、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 不可夾 | 3 | 155 | 21.9 | 5.9 | 27.8 |
| 0001 | O4 | 065-b_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 148 | 1.8 | 4.5 | 6.3 |
| 0001 | O5 | 006_mustard_bottle | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 30 | 1.8 | 2.6 | 4.4 |
| 0002 | O0 | 003_cracker_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 143 | 4.3 | 36.3 | 40.6 |
| 0002 | O1 | 065-b_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 112 | 1.9 | 25.9 | 27.8 |
| 0002 | O2 | 065-f_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 136 | 6.5 | 27.3 | 33.8 |
| 0002 | O3 | 077_rubiks_cube | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 108 | 1.8 | 32.8 | 34.5 |
| 0002 | O4 | 016_pear | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 137 | 6.6 | 26.9 | 33.5 |
| 0002 | O5 | 025_mug | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 56 | 1.8 | 14.2 | 16.0 |
| 0003 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 3 | 85 | 15.4 | 12.3 | 27.7 |
| 0003 | O1 | 007_tuna_fish_can | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 59 | 1.8 | 6.1 | 7.8 |
| 0003 | O2 | 036_wood_block | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 26 | 5.8 | 3.0 | 8.8 |
| 0003 | O3 | 026_sponge | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 162 | 6.2 | 10.5 | 16.7 |
| 0003 | O4 | 014_lemon | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 144 | 6.6 | 8.3 | 14.9 |
| 0003 | O5 | 005_tomato_soup_can | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 88 | 7.4 | 8.6 | 15.9 |
| 0004 | O0 | 008_pudding_box | under | 成功 | 否 | 3 | JSON、clear、OK | 可夾 | 2 | 152 | 9.0 | 12.3 | 21.3 |
| 0004 | O1 | 009_gelatin_box | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 96 | 6.3 | 6.7 | 13.0 |
| 0004 | O2 | 004_sugar_box | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 124 | 7.2 | 15.7 | 22.9 |
| 0004 | O3 | 056_tennis_ball | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 101 | 6.4 | 6.2 | 12.6 |
| 0004 | O4 | 050_medium_clamp | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 689 | 6.4 | 35.0 | 41.4 |
| 0004 | O5 | 019_pitcher_base | free | 失敗 | 否 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、clear | 不可夾 | 9 | 914 | 14.9 | 62.2 | 77.1 |
| 0005 | O0 | 008_pudding_box | under | 成功 | 否 | 3 | JSON、clear、OK | 可夾 | 2 | 186 | 9.0 | 30.4 | 39.4 |
| 0005 | O1 | 065-g_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 98 | 6.3 | 19.1 | 25.5 |
| 0005 | O2 | 054_softball | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 124 | 7.2 | 32.2 | 39.4 |
| 0005 | O3 | 044_flat_screwdriver | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 434 | 7.2 | 41.9 | 49.1 |
| 0005 | O4 | 018_plum | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 242 | 7.1 | 33.8 | 40.9 |
| 0005 | O5 | 052_extra_large_clamp | free | 失敗 | 否 | 6 | no_grasp、format、no_grasp、format、no_grasp、format | 不可夾 | 1 | 0 | 12.4 | 1.3 | 13.7 |
| 0175 | O0 | 008_pudding_box | under | 成功 | 否 | 3 | JSON、clear、OK | 可夾 | 2 | 206 | 9.1 | 10.1 | 19.2 |
| 0175 | O1 | 065-c_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 150 | 6.4 | 5.7 | 12.1 |
| 0175 | O2 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | JSON、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 不可夾 | 2 | 151 | 19.3 | 7.0 | 26.4 |
| 0175 | O3 | 065-a_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 151 | 6.2 | 6.4 | 12.7 |
| 0175 | O4 | 012_strawberry | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 199 | 1.8 | 5.5 | 7.3 |
| 0175 | O5 | 031_spoon | free | 失敗 | 否 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 不可夾 | 3 | 478 | 14.8 | 20.1 | 34.9 |
| 0176 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 2 | 93 | 14.2 | 9.1 | 23.3 |
| 0176 | O1 | 065-i_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 93 | 6.4 | 6.5 | 12.9 |
| 0176 | O2 | 009_gelatin_box | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 250 | 7.3 | 9.8 | 17.1 |
| 0176 | O3 | 061_foam_brick | free | 失敗 | 否 | 6 | JSON、clear、done_position、done_position、done_position、done_position | 未送 | 0 | 0 | 20.1 | 0.0 | 20.1 |
| 0176 | O4 | 053_mini_soccer_ball | free | 失敗 | 否 | 6 | JSON、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 不可夾 | 3 | 243 | 22.3 | 12.1 | 34.4 |
| 0176 | O5 | 025_mug | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 56 | 1.7 | 4.2 | 5.9 |
| 0177 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 2 | 56 | 14.1 | 7.6 | 21.7 |
| 0177 | O1 | 008_pudding_box | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 56 | 6.6 | 5.1 | 11.6 |
| 0177 | O2 | 002_master_chef_can | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 84 | 7.4 | 19.7 | 27.1 |
| 0177 | O3 | 007_tuna_fish_can | free | 失敗 | 否 | 6 | JSON、clear、done_position、done_position、done_position、done_position | 未送 | 0 | 0 | 20.0 | 0.0 | 20.1 |
| 0177 | O4 | 056_tennis_ball | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 3 | 216 | 7.9 | 20.0 | 27.9 |
| 0177 | O5 | 065-b_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 148 | 1.8 | 7.7 | 9.5 |
| 0178 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 2 | 107 | 14.2 | 10.4 | 24.7 |
| 0178 | O1 | 065-d_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 107 | 6.4 | 7.4 | 13.8 |
| 0178 | O2 | 008_pudding_box | under | 成功 | 否 | 3 | JSON、clear、OK | 可夾 | 2 | 200 | 9.0 | 13.4 | 22.4 |
| 0178 | O3 | 065-b_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 144 | 6.4 | 9.2 | 15.6 |
| 0178 | O4 | 014_lemon | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 3 | 401 | 7.8 | 24.0 | 31.8 |
| 0178 | O5 | 065-a_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 155 | 6.4 | 9.5 | 15.9 |
| 0179 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 2 | 28 | 14.2 | 8.9 | 23.1 |
| 0179 | O1 | 002_master_chef_can | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 28 | 6.4 | 7.1 | 13.5 |
| 0179 | O2 | 026_sponge | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 312 | 7.3 | 7.4 | 14.7 |
| 0179 | O3 | 061_foam_brick | free | 失敗 | 否 | 6 | JSON、clear、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 可夾 | 2 | 312 | 18.1 | 8.1 | 26.2 |
| 0179 | O4 | 038_padlock | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 1178 | 6.6 | 26.7 | 33.2 |
| 0179 | O5 | 065-i_cups | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 95 | 1.7 | 16.5 | 18.3 |
| 0363 | O0 | 008_pudding_box | under | 成功 | 否 | 2 | clear、OK | 可夾 | 2 | 82 | 4.3 | 6.7 | 10.9 |
| 0363 | O1 | 036_wood_block | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 26 | 1.7 | 2.3 | 4.0 |
| 0363 | O2 | 026_sponge | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 182 | 7.5 | 8.2 | 15.7 |
| 0363 | O3 | 004_sugar_box | free | 失敗 | 否 | 6 | JSON、clear、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 可夾 | 2 | 182 | 18.2 | 8.3 | 26.5 |
| 0363 | O4 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 3 | 84 | 14.7 | 6.4 | 21.2 |
| 0363 | O5 | 025_mug | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 58 | 6.5 | 3.4 | 9.9 |
| 0364 | O0 | 008_pudding_box | under | 成功 | 否 | 3 | JSON、clear、OK | 可夾 | 2 | 199 | 9.3 | 8.6 | 17.9 |
| 0364 | O1 | 065-e_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 143 | 6.6 | 4.5 | 11.1 |
| 0364 | O2 | 009_gelatin_box | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 246 | 7.4 | 12.3 | 19.8 |
| 0364 | O3 | 061_foam_brick | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 146 | 6.4 | 8.2 | 14.6 |
| 0364 | O4 | 007_tuna_fish_can | under | 成功 | 否 | 3 | JSON、clear、OK | 可夾 | 2 | 241 | 9.2 | 6.9 | 16.1 |
| 0364 | O5 | 065-c_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 150 | 6.6 | 3.8 | 10.4 |
| 0365 | O0 | 008_pudding_box | under | 成功 | 否 | 3 | JSON、clear、OK | 可夾 | 2 | 196 | 9.1 | 19.5 | 28.7 |
| 0365 | O1 | 065-c_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 110 | 6.5 | 6.6 | 13.2 |
| 0365 | O2 | 003_cracker_box | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 173 | 7.5 | 6.9 | 14.3 |
| 0365 | O3 | 065-b_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 144 | 6.4 | 4.9 | 11.4 |
| 0365 | O4 | 009_gelatin_box | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 244 | 7.4 | 8.9 | 16.4 |
| 0365 | O5 | 077_rubiks_cube | free | 失敗 | 否 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 未送 | 0 | 0 | 14.4 | 0.0 | 14.4 |
| 0366 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 2 | 26 | 14.0 | 4.4 | 18.4 |
| 0366 | O1 | 036_wood_block | free | 成功 | 是 | 1 | OK | 可夾 | 1 | 26 | 1.7 | 2.3 | 4.0 |
| 0366 | O2 | 009_gelatin_box | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 243 | 7.4 | 9.3 | 16.8 |
| 0366 | O3 | 065-e_cups | free | 失敗 | 否 | 6 | JSON、JSON、JSON、JSON、JSON、JSON | 未送 | 0 | 0 | 11.5 | 0.0 | 11.5 |
| 0366 | O4 | 002_master_chef_can | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 139 | 7.5 | 7.3 | 14.8 |
| 0366 | O5 | 065-b_cups | free | 失敗 | 否 | 6 | JSON、JSON、JSON、JSON、JSON、JSON | 未送 | 0 | 0 | 11.5 | 0.0 | 11.5 |
| 0367 | O0 | 071_nine_hole_peg_test | under | 失敗 | 否 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 不可夾 | 2 | 28 | 14.0 | 9.9 | 23.9 |
| 0367 | O1 | 004_sugar_box | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 28 | 6.7 | 7.8 | 14.5 |
| 0367 | O2 | 036_wood_block | under | 成功 | 否 | 3 | JSON、clear、OK | 可夾 | 2 | 170 | 9.2 | 7.7 | 16.9 |
| 0367 | O3 | 065-c_cups | free | 成功 | 否 | 2 | JSON、OK | 可夾 | 1 | 144 | 6.6 | 5.5 | 12.1 |
| 0367 | O4 | 008_pudding_box | under | 成功 | 否 | 2 | JSON、OK | 可夾 | 2 | 166 | 7.2 | 7.2 | 14.5 |
| 0367 | O5 | 010_potted_meat_can | free | 失敗 | 否 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 未送 | 0 | 0 | 14.1 | 0.0 | 14.1 |

## g4：prompt 加三句「只能」規定（2026-10-23，commit e12d7b6；差異表 D7）
依據：SayPlan 只在 prompt 規定輸出欄位與「json.loads 可解析」；其引用的 Wake et al. 2023（arXiv 2304.03893）Fig. 5 另明寫
「Only the behaviors defined in the "ROBOT ACTION LIST" will be used.」「Only objects defined in the input dictionary will be used for the object name.」。
其他論文做法（已讀原文）：Huang et al. 2022（arXiv 2201.07207）事後以 RoBERTa 句向量把輸出對應到最相近的合法動作；SayCan（arXiv 2204.01691）不自由生成、對預列技能打分。皆未用受限解碼。
改動：HEADER 末加 D7 三句；其餘同 g3（流程、範例、檢查器、解析、夾取規則）→ g3 vs g4 為單一變因。
執行：stkb6_scene0366 先跑（g3 該場 O3/O5 重抄題目失敗）→ 其餘 54 場。輸出 `data/eval/llm_label_plan_stkb{3,4,5,6}_geo_g4/`。
分母 240 題（stkb3 60、stkb4 40、stkb5 50、stkb6 90），**排除項：無**。

| 組 | 版本 | 題數 | 第一輪可行 | 第一輪可行 % | 規劃成功 | 成功 % | 平均生成次數 | 不可行輪次原因 |
|---|---|---|---|---|---|---|---|---|
| stkb3 | g3 | 60 | 34 | 56.7 | 48 | 80.0 | 2.27 | no_grasp 56、clear 30、not_hold_target 2 |
| stkb3 | g4 | 60 | 36 | 60.0 | 48 | 80.0 | 2.22 | no_grasp 54、clear 30、not_hold_target 1 |
| stkb4 | g3 | 40 | 15 | 37.5 | 28 | 70.0 | 2.85 | no_grasp 30、clear 26、done_position 12、format 6、in_the_way 6、gripper_empty 4、not_hold_target 2 |
| stkb4 | g4 | 40 | 18 | 45.0 | 28 | 70.0 | 2.88 | no_grasp 39、clear 25、done_position 8、in_the_way 6、not_hold_target 5、gripper_empty 4 |
| stkb5 | g3 | 50 | 20 | 40.0 | 35 | 70.0 | 2.82 | JSON 40、no_grasp 34、clear 25、not_hold_target 4、in_the_way 3 |
| stkb5 | g4 | 50 | 30 | 60.0 | 40 | 80.0 | 2.22 | no_grasp 36、clear 28、not_hold_target 4、in_the_way 3 |
| stkb6 | g3 | 90 | 13 | 14.4 | 67 | 74.4 | 2.97 | JSON 71、no_grasp 58、clear 40、done_position 20、not_hold_target 8、format 3 |
| stkb6 | g4 | 90 | 50 | 55.6 | 70 | 77.8 | 2.40 | no_grasp 65、clear 55、done_position 22、not_hold_target 4 |

分層（g4）：
| 組 | 層 | 題數 | 第一輪可行 | 規劃成功 | 平均生成次數 |
|---|---|---|---|---|---|
| stkb3 | under | 20 | 3 | 14 | 3.05 |
| stkb3 | free | 40 | 33 | 34 | 1.80 |
| stkb4 | under | 15 | 5 | 12 | 2.47 |
| stkb4 | free | 25 | 13 | 16 | 3.12 |
| stkb5 | under | 15 | 1 | 10 | 3.27 |
| stkb5 | free | 35 | 29 | 30 | 1.77 |
| stkb6 | under | 30 | 3 | 21 | 3.10 |
| stkb6 | free | 60 | 47 | 49 | 2.05 |

- **輸出只有 JSON**：g4 全部 575 輪，計畫 JSON 前後皆無其他文字（g3 常見的「Planner:」前綴、自寫「Plan Verified」、重抄題目全部消失）；JSON 失敗與 format（如 move）0 輪。done_position 仍有（stkb4 8、stkb6 22）。
- 逐題 g3 → g4：成功↔成功 175、失敗↔失敗 51、**失敗→成功 11**、**成功→失敗 3**：
  - 失敗→成功：stkb4 0204 O3；stkb5 0189/0190/0191/0192/0193 O3；stkb6 0176 O3、0179 O3、0363 O3、0366 O3、0366 O5（g3 多為重抄題目或方向讀反）。
  - 成功→失敗：stkb4 0202 O3（6 輪 done_position）；stkb6 0363 O5、0366 O1（6 輪在 clear 與 no_grasp 間交替，計畫拿錯目標）。原因【待驗證】。
- 耗時（t_total，秒）：stkb3 平均 12.4／最大 44.6（合計 744）；stkb4 15.4／39.3（616）；stkb5 30.9／113.2（1546）；stkb6 16.3／81.8（1470）。

### g4 逐題（全部 240 題，含 g3 對照）

#### stkb3（60 題）
| 場景 | 目標 | GT 名 | 層 | g3 結果 | g4 結果 | g3 生成次數 | g4 生成次數 | g4 各輪結果 | g4 oracle 呼叫 | g4 MoveIt 檢查 | g4 Σt_gen s | g4 Σt_check s | g4 t_total s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0001 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 84 | 4.0 | 11.4 | 15.5 |
| 0001 | O1 | 004_sugar_box | free | 成功 | 成功 | 1 | 1 | OK | 1 | 28 | 1.6 | 7.8 | 9.4 |
| 0001 | O2 | 065-a_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 151 | 1.6 | 4.3 | 6.0 |
| 0002 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 199 | 4.1 | 7.2 | 11.3 |
| 0002 | O1 | 065-e_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 143 | 1.7 | 4.0 | 5.7 |
| 0002 | O2 | 077_rubiks_cube | free | 成功 | 成功 | 1 | 1 | OK | 1 | 110 | 1.6 | 2.8 | 4.5 |
| 0003 | O0 | 002_master_chef_can | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 472 | 4.1 | 19.3 | 23.3 |
| 0003 | O1 | 038_padlock | free | 成功 | 成功 | 1 | 1 | OK | 1 | 447 | 1.7 | 16.2 | 17.9 |
| 0003 | O2 | 019_pitcher_base | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 3 | 447 | 14.3 | 17.0 | 31.3 |
| 0004 | O0 | 002_master_chef_can | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 134 | 4.0 | 11.3 | 15.2 |
| 0004 | O1 | 065-c_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 107 | 1.8 | 7.6 | 9.4 |
| 0004 | O2 | 042_adjustable_wrench | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 1 | 0 | 11.1 | 0.5 | 11.6 |
| 0005 | O0 | 007_tuna_fish_can | under | 成功 | 成功 | 1 | 1 | OK | 2 | 246 | 2.5 | 7.6 | 10.1 |
| 0005 | O1 | 065-a_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 155 | 1.7 | 3.9 | 5.6 |
| 0005 | O2 | 038_padlock | free | 成功 | 成功 | 1 | 1 | OK | 1 | 1116 | 1.8 | 25.4 | 27.2 |
| 0006 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | no_grasp、clear、no_grasp、clear、no_grasp、clear | 2 | 96 | 15.8 | 5.1 | 20.9 |
| 0006 | O1 | 009_gelatin_box | free | 成功 | 成功 | 1 | 1 | OK | 1 | 96 | 1.7 | 4.3 | 6.0 |
| 0006 | O2 | 030_fork | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 3 | 96 | 14.6 | 4.8 | 19.4 |
| 0007 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 102 | 13.6 | 7.0 | 20.5 |
| 0007 | O1 | 065-g_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 102 | 1.7 | 6.1 | 7.8 |
| 0007 | O2 | 006_mustard_bottle | free | 成功 | 成功 | 1 | 1 | OK | 1 | 30 | 1.6 | 2.9 | 4.5 |
| 0008 | O0 | 036_wood_block | under | 成功 | 成功 | 1 | 1 | OK | 2 | 177 | 2.5 | 42.1 | 44.6 |
| 0008 | O1 | 065-a_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 151 | 1.7 | 33.9 | 35.6 |
| 0008 | O2 | 015_peach | free | 成功 | 成功 | 1 | 1 | OK | 1 | 141 | 1.6 | 34.1 | 35.7 |
| 0009 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 164 | 4.0 | 8.8 | 12.8 |
| 0009 | O1 | 061_foam_brick | free | 成功 | 成功 | 1 | 1 | OK | 1 | 108 | 1.6 | 5.2 | 6.8 |
| 0009 | O2 | 053_mini_soccer_ball | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 3 | 108 | 13.7 | 6.3 | 20.0 |
| 0010 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | no_grasp、clear、no_grasp、clear、no_grasp、clear | 2 | 58 | 15.0 | 4.6 | 19.6 |
| 0010 | O1 | 025_mug | free | 成功 | 成功 | 1 | 1 | OK | 1 | 58 | 1.7 | 3.5 | 5.2 |
| 0010 | O2 | 011_banana | free | 成功 | 成功 | 1 | 1 | OK | 1 | 145 | 1.6 | 8.5 | 10.1 |
| 0011 | O0 | 026_sponge | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 175 | 4.1 | 6.9 | 11.0 |
| 0011 | O1 | 004_sugar_box | free | 成功 | 成功 | 1 | 1 | OK | 1 | 31 | 1.6 | 1.9 | 3.5 |
| 0011 | O2 | 065-c_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 108 | 1.6 | 5.5 | 7.1 |
| 0012 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 117 | 4.0 | 5.9 | 9.9 |
| 0012 | O1 | 065-h_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 61 | 1.7 | 2.7 | 4.4 |
| 0012 | O2 | 065-f_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 136 | 1.6 | 3.7 | 5.3 |
| 0013 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 155 | 4.0 | 8.8 | 12.8 |
| 0013 | O1 | 007_tuna_fish_can | free | 成功 | 成功 | 3 | 1 | OK | 1 | 63 | 1.6 | 4.0 | 5.6 |
| 0013 | O2 | 021_bleach_cleanser | free | 成功 | 成功 | 1 | 1 | OK | 1 | 30 | 1.6 | 2.0 | 3.6 |
| 0014 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 88 | 13.4 | 5.3 | 18.7 |
| 0014 | O1 | 065-j_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 88 | 1.7 | 4.1 | 5.7 |
| 0014 | O2 | 052_extra_large_clamp | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 1 | 0 | 11.1 | 0.5 | 11.5 |
| 0015 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 81 | 4.0 | 5.1 | 9.1 |
| 0015 | O1 | 002_master_chef_can | free | 成功 | 成功 | 1 | 1 | OK | 1 | 25 | 1.6 | 2.2 | 3.8 |
| 0015 | O2 | 003_cracker_box | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 3 | 25 | 14.1 | 14.5 | 28.6 |
| 0016 | O0 | 009_gelatin_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 237 | 4.0 | 8.5 | 12.4 |
| 0016 | O1 | 065-e_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 137 | 1.7 | 4.4 | 6.0 |
| 0016 | O2 | 065-h_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 95 | 1.6 | 3.0 | 4.6 |
| 0017 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 97 | 13.3 | 4.9 | 18.1 |
| 0017 | O1 | 065-h_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 97 | 1.7 | 3.8 | 5.5 |
| 0017 | O2 | 025_mug | free | 成功 | 成功 | 1 | 1 | OK | 1 | 56 | 1.6 | 3.0 | 4.6 |
| 0018 | O0 | 005_tomato_soup_can | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 180 | 4.0 | 7.3 | 11.4 |
| 0018 | O1 | 065-a_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 151 | 1.7 | 4.4 | 6.0 |
| 0018 | O2 | 036_wood_block | free | 成功 | 成功 | 1 | 1 | OK | 1 | 26 | 1.6 | 1.9 | 3.5 |
| 0019 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 58 | 13.3 | 4.1 | 17.4 |
| 0019 | O1 | 025_mug | free | 成功 | 成功 | 1 | 1 | OK | 1 | 58 | 1.7 | 2.8 | 4.5 |
| 0019 | O2 | 008_pudding_box | free | 成功 | 成功 | 1 | 1 | OK | 1 | 56 | 1.6 | 2.6 | 4.2 |
| 0020 | O0 | 002_master_chef_can | under | 成功 | 成功 | 2 | 1 | OK | 2 | 88 | 2.5 | 9.3 | 11.8 |
| 0020 | O1 | 007_tuna_fish_can | free | 成功 | 成功 | 3 | 3 | clear、not_hold_target、OK | 2 | 88 | 6.6 | 8.6 | 15.2 |
| 0020 | O2 | 054_softball | free | 成功 | 成功 | 1 | 1 | OK | 1 | 26 | 1.6 | 2.5 | 4.1 |

#### stkb4（40 題）
| 場景 | 目標 | GT 名 | 層 | g3 結果 | g4 結果 | g3 生成次數 | g4 生成次數 | g4 各輪結果 | g4 oracle 呼叫 | g4 MoveIt 檢查 | g4 Σt_gen s | g4 Σt_check s | g4 t_total s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0001 | O0 | 003_cracker_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 173 | 4.2 | 8.3 | 12.5 |
| 0001 | O1 | 065-b_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 144 | 1.7 | 4.9 | 6.5 |
| 0001 | O2 | 051_large_clamp | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 1 | 0 | 10.9 | 0.6 | 11.6 |
| 0001 | O3 | 021_bleach_cleanser | free | 成功 | 成功 | 1 | 1 | OK | 1 | 30 | 1.6 | 2.4 | 4.0 |
| 0002 | O0 | 009_gelatin_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 244 | 4.0 | 34.0 | 38.0 |
| 0002 | O1 | 065-b_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 144 | 1.7 | 23.0 | 24.7 |
| 0002 | O2 | 016_pear | free | 成功 | 成功 | 1 | 1 | OK | 1 | 137 | 1.6 | 22.9 | 24.6 |
| 0002 | O3 | 019_pitcher_base | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 1 | 0 | 10.9 | 1.2 | 12.1 |
| 0003 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 200 | 4.0 | 8.2 | 12.2 |
| 0003 | O1 | 065-b_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 144 | 1.7 | 4.6 | 6.3 |
| 0003 | O2 | 029_plate | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 3 | 144 | 14.1 | 5.5 | 19.6 |
| 0003 | O3 | 024_bowl | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、clear、not_hold_target | 6 | 200 | 14.1 | 9.0 | 23.1 |
| 0004 | O0 | 009_gelatin_box | under | 成功 | 成功 | 2 | 1 | OK | 2 | 244 | 2.5 | 8.2 | 10.7 |
| 0004 | O1 | 077_rubiks_cube | free | 成功 | 成功 | 1 | 1 | OK | 1 | 144 | 1.7 | 4.2 | 5.9 |
| 0004 | O2 | 043_phillips_screwdriver | free | 成功 | 成功 | 1 | 1 | OK | 1 | 162 | 1.6 | 5.2 | 6.8 |
| 0004 | O3 | 033_spatula | free | 成功 | 成功 | 1 | 1 | OK | 1 | 97 | 1.6 | 3.0 | 4.6 |
| 0005 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 1 | OK | 2 | 202 | 2.5 | 7.5 | 10.0 |
| 0005 | O1 | 061_foam_brick | free | 成功 | 成功 | 1 | 1 | OK | 1 | 146 | 1.7 | 4.1 | 5.7 |
| 0005 | O2 | 065-i_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 91 | 1.6 | 3.2 | 4.7 |
| 0005 | O3 | 040_large_marker | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 1 | 164 | 10.9 | 3.7 | 14.6 |
| 0200 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 1 | OK | 2 | 84 | 2.5 | 6.4 | 8.9 |
| 0200 | O1 | 036_wood_block | free | 成功 | 成功 | 1 | 3 | clear、not_hold_target、OK | 2 | 84 | 6.6 | 5.1 | 11.7 |
| 0200 | O2 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 146 | 13.8 | 4.4 | 18.1 |
| 0200 | O3 | 010_potted_meat_can | free | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 2 | 146 | 18.2 | 4.2 | 22.4 |
| 0201 | O0 | 008_pudding_box | under | 失敗 | 失敗 | 6 | 6 | in_the_way、clear、in_the_way、clear、in_the_way、clear | 1 | 113 | 18.0 | 21.3 | 39.3 |
| 0201 | O1 | 010_potted_meat_can | free | 失敗 | 失敗 | 6 | 6 | clear、in_the_way、clear、in_the_way、clear、in_the_way | 1 | 113 | 16.7 | 19.9 | 36.7 |
| 0201 | O2 | 036_wood_block | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 117 | 4.0 | 6.1 | 10.1 |
| 0201 | O3 | 007_tuna_fish_can | free | 失敗 | 失敗 | 6 | 6 | clear、not_hold_target、gripper_empty、gripper_empty、gripper_empty、gripper_empty | 2 | 117 | 13.1 | 6.2 | 19.3 |
| 0202 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 1 | OK | 2 | 81 | 2.5 | 5.6 | 8.1 |
| 0202 | O1 | 002_master_chef_can | free | 成功 | 成功 | 3 | 3 | clear、not_hold_target、OK | 2 | 81 | 6.5 | 4.6 | 11.1 |
| 0202 | O2 | 036_wood_block | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 134 | 4.0 | 17.7 | 21.7 |
| 0202 | O3 | 065-c_cups | free | 成功 | 失敗 | 1 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 0 | 0 | 12.6 | 0.0 | 12.6 |
| 0203 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 194 | 4.0 | 8.1 | 12.1 |
| 0203 | O1 | 065-f_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 138 | 1.7 | 4.6 | 6.3 |
| 0203 | O2 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 100 | 13.9 | 4.8 | 18.7 |
| 0203 | O3 | 065-g_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 100 | 1.6 | 4.6 | 6.2 |
| 0204 | O0 | 009_gelatin_box | under | 成功 | 成功 | 2 | 1 | OK | 2 | 600 | 2.5 | 15.4 | 18.0 |
| 0204 | O1 | 038_padlock | free | 成功 | 成功 | 1 | 1 | OK | 1 | 500 | 1.7 | 11.4 | 13.1 |
| 0204 | O2 | 005_tomato_soup_can | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 140 | 4.0 | 24.3 | 28.2 |
| 0204 | O3 | 065-a_cups | free | 失敗 | 成功 | 6 | 5 | done_position、done_position、clear、not_hold_target、OK | 2 | 140 | 10.9 | 24.4 | 35.3 |

#### stkb5（50 題）
| 場景 | 目標 | GT 名 | 層 | g3 結果 | g4 結果 | g3 生成次數 | g4 生成次數 | g4 各輪結果 | g4 oracle 呼叫 | g4 MoveIt 檢查 | g4 Σt_gen s | g4 Σt_check s | g4 t_total s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0001 | O0 | 026_sponge | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 551 | 4.2 | 25.4 | 29.6 |
| 0001 | O1 | 038_padlock | free | 成功 | 成功 | 1 | 1 | OK | 1 | 403 | 1.7 | 16.7 | 18.3 |
| 0001 | O2 | 065-c_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 112 | 1.6 | 18.1 | 19.7 |
| 0001 | O3 | 032_knife | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 8 | 1298 | 14.2 | 58.8 | 73.1 |
| 0001 | O4 | 053_mini_soccer_ball | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、clear、not_hold_target | 7 | 1446 | 13.9 | 64.8 | 78.8 |
| 0002 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 689 | 13.5 | 19.7 | 33.2 |
| 0002 | O1 | 050_medium_clamp | free | 成功 | 成功 | 1 | 1 | OK | 1 | 689 | 1.7 | 17.7 | 19.4 |
| 0002 | O2 | 006_mustard_bottle | free | 成功 | 成功 | 1 | 1 | OK | 1 | 30 | 1.6 | 2.2 | 3.9 |
| 0002 | O3 | 029_plate | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、clear、no_grasp | 8 | 777 | 14.3 | 27.2 | 41.5 |
| 0002 | O4 | 025_mug | free | 成功 | 成功 | 1 | 1 | OK | 1 | 58 | 1.6 | 4.7 | 6.3 |
| 0003 | O0 | 002_master_chef_can | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 221 | 4.0 | 46.7 | 50.8 |
| 0003 | O1 | 077_rubiks_cube | free | 成功 | 成功 | 1 | 1 | OK | 1 | 192 | 1.7 | 36.3 | 38.0 |
| 0003 | O2 | 055_baseball | free | 成功 | 成功 | 1 | 1 | OK | 1 | 98 | 1.6 | 22.9 | 24.5 |
| 0003 | O3 | 040_large_marker | free | 失敗 | 失敗 | 6 | 6 | in_the_way、no_grasp、in_the_way、no_grasp、in_the_way、no_grasp | 3 | 552 | 14.6 | 98.5 | 113.2 |
| 0003 | O4 | 014_lemon | free | 成功 | 成功 | 1 | 1 | OK | 1 | 144 | 1.6 | 34.7 | 36.3 |
| 0004 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 181 | 13.5 | 10.1 | 23.6 |
| 0004 | O1 | 026_sponge | free | 成功 | 成功 | 1 | 1 | OK | 1 | 181 | 1.7 | 8.5 | 10.2 |
| 0004 | O2 | 061_foam_brick | free | 成功 | 成功 | 2 | 1 | OK | 1 | 102 | 1.6 | 9.6 | 11.3 |
| 0004 | O3 | 007_tuna_fish_can | free | 成功 | 成功 | 2 | 1 | OK | 1 | 91 | 1.6 | 3.7 | 5.3 |
| 0004 | O4 | 065-j_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 86 | 1.5 | 3.5 | 5.0 |
| 0005 | O0 | 002_master_chef_can | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 135 | 3.9 | 51.1 | 55.0 |
| 0005 | O1 | 065-c_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 110 | 1.7 | 38.1 | 39.8 |
| 0005 | O2 | 013_apple | free | 成功 | 成功 | 1 | 1 | OK | 1 | 130 | 1.7 | 42.5 | 44.2 |
| 0005 | O3 | 017_orange | free | 成功 | 成功 | 1 | 1 | OK | 1 | 136 | 1.6 | 48.6 | 50.2 |
| 0005 | O4 | 038_padlock | free | 成功 | 成功 | 1 | 1 | OK | 1 | 179 | 1.7 | 75.5 | 77.2 |
| 0189 | O0 | 036_wood_block | under | 成功 | 成功 | 2 | 1 | OK | 2 | 59 | 2.5 | 29.0 | 31.6 |
| 0189 | O1 | 005_tomato_soup_can | free | 成功 | 成功 | 2 | 1 | OK | 1 | 31 | 1.8 | 15.3 | 17.1 |
| 0189 | O2 | 009_gelatin_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 257 | 4.1 | 100.7 | 104.8 |
| 0189 | O3 | 065-a_cups | free | 失敗 | 成功 | 6 | 1 | OK | 1 | 157 | 1.6 | 58.3 | 60.0 |
| 0189 | O4 | 057_racquetball | free | 成功 | 成功 | 2 | 1 | OK | 1 | 146 | 1.6 | 59.2 | 60.8 |
| 0190 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 81 | 4.1 | 6.5 | 10.5 |
| 0190 | O1 | 002_master_chef_can | free | 成功 | 成功 | 1 | 3 | clear、not_hold_target、OK | 2 | 81 | 6.6 | 5.2 | 11.9 |
| 0190 | O2 | 007_tuna_fish_can | under | 成功 | 成功 | 3 | 2 | clear、OK | 2 | 241 | 4.2 | 8.4 | 12.5 |
| 0190 | O3 | 065-c_cups | free | 失敗 | 成功 | 6 | 1 | OK | 1 | 150 | 1.6 | 4.9 | 6.6 |
| 0190 | O4 | 031_spoon | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、clear、not_hold_target、no_grasp、no_grasp | 4 | 569 | 13.8 | 19.6 | 33.4 |
| 0191 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | no_grasp、clear、not_hold_target、clear、no_grasp、clear | 4 | 311 | 14.7 | 15.8 | 30.5 |
| 0191 | O1 | 065-c_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 146 | 1.7 | 5.1 | 6.8 |
| 0191 | O2 | 036_wood_block | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 165 | 4.1 | 8.8 | 12.8 |
| 0191 | O3 | 065-d_cups | free | 失敗 | 成功 | 6 | 1 | OK | 1 | 139 | 1.6 | 7.0 | 8.6 |
| 0191 | O4 | 003_cracker_box | free | 成功 | 成功 | 1 | 1 | OK | 1 | 29 | 1.6 | 2.1 | 3.7 |
| 0192 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 275 | 13.5 | 59.4 | 72.9 |
| 0192 | O1 | 050_medium_clamp | free | 成功 | 成功 | 1 | 1 | OK | 1 | 275 | 1.5 | 23.7 | 25.2 |
| 0192 | O2 | 002_master_chef_can | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 157 | 3.6 | 20.1 | 23.7 |
| 0192 | O3 | 065-f_cups | free | 失敗 | 成功 | 6 | 1 | OK | 1 | 132 | 1.6 | 25.3 | 27.0 |
| 0192 | O4 | 016_pear | free | 成功 | 成功 | 1 | 1 | OK | 1 | 141 | 1.6 | 25.7 | 27.3 |
| 0193 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 107 | 13.4 | 6.9 | 20.3 |
| 0193 | O1 | 065-d_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 107 | 1.7 | 5.2 | 6.9 |
| 0193 | O2 | 002_master_chef_can | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 56 | 4.1 | 7.0 | 11.0 |
| 0193 | O3 | 005_tomato_soup_can | free | 失敗 | 成功 | 6 | 1 | OK | 1 | 31 | 1.6 | 4.9 | 6.5 |
| 0193 | O4 | 065-j_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 86 | 1.6 | 3.3 | 4.9 |

#### stkb6（90 題）
| 場景 | 目標 | GT 名 | 層 | g3 結果 | g4 結果 | g3 生成次數 | g4 生成次數 | g4 各輪結果 | g4 oracle 呼叫 | g4 MoveIt 檢查 | g4 Σt_gen s | g4 Σt_check s | g4 t_total s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0001 | O0 | 077_rubiks_cube | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 261 | 4.3 | 11.0 | 15.3 |
| 0001 | O1 | 065-a_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 155 | 1.7 | 4.6 | 6.4 |
| 0001 | O2 | 030_fork | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 3 | 155 | 14.3 | 6.3 | 20.6 |
| 0001 | O3 | 024_bowl | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 3 | 155 | 14.4 | 6.3 | 20.7 |
| 0001 | O4 | 065-b_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 148 | 1.7 | 4.8 | 6.4 |
| 0001 | O5 | 006_mustard_bottle | free | 成功 | 成功 | 1 | 1 | OK | 1 | 30 | 1.6 | 2.4 | 4.0 |
| 0002 | O0 | 003_cracker_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 143 | 4.1 | 36.6 | 40.7 |
| 0002 | O1 | 065-b_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 112 | 1.7 | 26.1 | 27.9 |
| 0002 | O2 | 065-f_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 136 | 1.6 | 27.5 | 29.2 |
| 0002 | O3 | 077_rubiks_cube | free | 成功 | 成功 | 1 | 1 | OK | 1 | 108 | 1.6 | 32.9 | 34.5 |
| 0002 | O4 | 016_pear | free | 成功 | 成功 | 2 | 1 | OK | 1 | 137 | 1.6 | 26.9 | 28.5 |
| 0002 | O5 | 025_mug | free | 成功 | 成功 | 1 | 1 | OK | 1 | 56 | 1.5 | 12.5 | 14.1 |
| 0003 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 59 | 13.7 | 9.6 | 23.3 |
| 0003 | O1 | 007_tuna_fish_can | free | 成功 | 成功 | 1 | 1 | OK | 1 | 59 | 1.6 | 6.1 | 7.8 |
| 0003 | O2 | 036_wood_block | free | 成功 | 成功 | 2 | 1 | OK | 1 | 26 | 1.6 | 3.4 | 5.0 |
| 0003 | O3 | 026_sponge | free | 成功 | 成功 | 2 | 1 | OK | 1 | 162 | 1.6 | 10.4 | 12.0 |
| 0003 | O4 | 014_lemon | free | 成功 | 成功 | 2 | 1 | OK | 1 | 144 | 1.6 | 8.7 | 10.4 |
| 0003 | O5 | 005_tomato_soup_can | free | 成功 | 成功 | 2 | 1 | OK | 1 | 29 | 1.6 | 3.4 | 5.0 |
| 0004 | O0 | 008_pudding_box | under | 成功 | 成功 | 3 | 2 | clear、OK | 2 | 152 | 4.1 | 13.2 | 17.3 |
| 0004 | O1 | 009_gelatin_box | free | 成功 | 成功 | 2 | 1 | OK | 1 | 96 | 1.7 | 7.2 | 8.9 |
| 0004 | O2 | 004_sugar_box | free | 成功 | 成功 | 2 | 1 | OK | 1 | 28 | 1.7 | 10.0 | 11.7 |
| 0004 | O3 | 056_tennis_ball | free | 成功 | 成功 | 2 | 1 | OK | 1 | 101 | 1.7 | 7.1 | 8.8 |
| 0004 | O4 | 050_medium_clamp | free | 成功 | 成功 | 2 | 1 | OK | 1 | 689 | 1.7 | 37.1 | 38.7 |
| 0004 | O5 | 019_pitcher_base | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、clear | 9 | 914 | 14.6 | 67.2 | 81.8 |
| 0005 | O0 | 008_pudding_box | under | 成功 | 成功 | 3 | 2 | clear、OK | 2 | 186 | 4.1 | 39.5 | 43.6 |
| 0005 | O1 | 065-g_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 98 | 1.7 | 26.1 | 27.8 |
| 0005 | O2 | 054_softball | free | 成功 | 成功 | 2 | 1 | OK | 1 | 26 | 1.6 | 12.5 | 14.1 |
| 0005 | O3 | 044_flat_screwdriver | free | 成功 | 成功 | 2 | 1 | OK | 1 | 336 | 1.6 | 56.0 | 57.6 |
| 0005 | O4 | 018_plum | free | 成功 | 成功 | 2 | 1 | OK | 1 | 144 | 1.6 | 26.7 | 28.4 |
| 0005 | O5 | 052_extra_large_clamp | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 1 | 0 | 11.2 | 1.3 | 12.6 |
| 0175 | O0 | 008_pudding_box | under | 成功 | 成功 | 3 | 2 | clear、OK | 2 | 206 | 4.2 | 10.4 | 14.6 |
| 0175 | O1 | 065-c_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 150 | 1.8 | 6.0 | 7.7 |
| 0175 | O2 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 151 | 14.2 | 7.6 | 21.8 |
| 0175 | O3 | 065-a_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 151 | 1.7 | 6.8 | 8.4 |
| 0175 | O4 | 012_strawberry | free | 成功 | 成功 | 1 | 1 | OK | 1 | 199 | 1.7 | 5.6 | 7.3 |
| 0175 | O5 | 031_spoon | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、no_grasp、no_grasp、no_grasp、no_grasp | 3 | 478 | 14.5 | 21.3 | 35.8 |
| 0176 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | no_grasp、clear、no_grasp、clear、no_grasp、clear | 2 | 93 | 15.6 | 9.5 | 25.1 |
| 0176 | O1 | 065-i_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 93 | 1.7 | 6.7 | 8.4 |
| 0176 | O2 | 009_gelatin_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 250 | 4.2 | 10.2 | 14.4 |
| 0176 | O3 | 061_foam_brick | free | 失敗 | 成功 | 6 | 5 | done_position、done_position、clear、not_hold_target、OK | 2 | 250 | 11.3 | 10.1 | 21.4 |
| 0176 | O4 | 053_mini_soccer_ball | free | 失敗 | 失敗 | 6 | 6 | no_grasp、no_grasp、clear、not_hold_target、no_grasp、no_grasp | 4 | 250 | 13.7 | 11.9 | 25.6 |
| 0176 | O5 | 025_mug | free | 成功 | 成功 | 1 | 1 | OK | 1 | 56 | 1.7 | 4.3 | 6.0 |
| 0177 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 56 | 13.7 | 7.9 | 21.6 |
| 0177 | O1 | 008_pudding_box | free | 成功 | 成功 | 2 | 1 | OK | 1 | 56 | 1.7 | 5.2 | 6.8 |
| 0177 | O2 | 002_master_chef_can | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 84 | 3.8 | 17.9 | 21.7 |
| 0177 | O3 | 007_tuna_fish_can | free | 失敗 | 失敗 | 6 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 0 | 0 | 12.1 | 0.0 | 12.1 |
| 0177 | O4 | 056_tennis_ball | free | 成功 | 成功 | 2 | 1 | OK | 1 | 101 | 1.4 | 4.8 | 6.2 |
| 0177 | O5 | 065-b_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 148 | 1.5 | 6.6 | 8.1 |
| 0178 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 107 | 12.1 | 9.5 | 21.6 |
| 0178 | O1 | 065-d_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 107 | 1.5 | 6.9 | 8.4 |
| 0178 | O2 | 008_pudding_box | under | 成功 | 成功 | 3 | 2 | clear、OK | 2 | 200 | 3.6 | 11.9 | 15.5 |
| 0178 | O3 | 065-b_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 144 | 1.5 | 7.9 | 9.3 |
| 0178 | O4 | 014_lemon | free | 成功 | 成功 | 2 | 1 | OK | 1 | 150 | 1.5 | 10.2 | 11.6 |
| 0178 | O5 | 065-a_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 155 | 1.5 | 7.4 | 8.9 |
| 0179 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 28 | 12.0 | 8.4 | 20.4 |
| 0179 | O1 | 002_master_chef_can | free | 成功 | 成功 | 2 | 1 | OK | 1 | 28 | 1.4 | 6.7 | 8.1 |
| 0179 | O2 | 026_sponge | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 312 | 3.6 | 7.3 | 10.9 |
| 0179 | O3 | 061_foam_brick | free | 失敗 | 成功 | 6 | 1 | OK | 1 | 148 | 1.5 | 3.7 | 5.1 |
| 0179 | O4 | 038_padlock | free | 成功 | 成功 | 2 | 1 | OK | 1 | 1178 | 1.5 | 24.6 | 26.1 |
| 0179 | O5 | 065-i_cups | free | 成功 | 成功 | 1 | 1 | OK | 1 | 95 | 1.5 | 15.5 | 17.0 |
| 0363 | O0 | 008_pudding_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 82 | 3.6 | 6.4 | 10.0 |
| 0363 | O1 | 036_wood_block | free | 成功 | 成功 | 1 | 1 | OK | 1 | 26 | 1.5 | 2.2 | 3.6 |
| 0363 | O2 | 026_sponge | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 182 | 3.6 | 7.6 | 11.2 |
| 0363 | O3 | 004_sugar_box | free | 失敗 | 成功 | 6 | 1 | OK | 1 | 31 | 1.5 | 2.7 | 4.1 |
| 0363 | O4 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 58 | 12.4 | 3.4 | 15.9 |
| 0363 | O5 | 025_mug | free | 成功 | 失敗 | 2 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 3 | 84 | 14.1 | 5.5 | 19.6 |
| 0364 | O0 | 008_pudding_box | under | 成功 | 成功 | 3 | 1 | OK | 2 | 199 | 2.2 | 8.2 | 10.4 |
| 0364 | O1 | 065-e_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 143 | 1.5 | 4.2 | 5.8 |
| 0364 | O2 | 009_gelatin_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 246 | 3.6 | 11.4 | 15.0 |
| 0364 | O3 | 061_foam_brick | free | 成功 | 成功 | 2 | 5 | done_position、done_position、clear、not_hold_target、OK | 2 | 246 | 9.9 | 11.6 | 21.4 |
| 0364 | O4 | 007_tuna_fish_can | under | 成功 | 成功 | 3 | 2 | clear、OK | 2 | 241 | 3.6 | 6.5 | 10.1 |
| 0364 | O5 | 065-c_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 150 | 1.5 | 3.7 | 5.1 |
| 0365 | O0 | 008_pudding_box | under | 成功 | 成功 | 3 | 1 | OK | 2 | 196 | 2.3 | 20.5 | 22.8 |
| 0365 | O1 | 065-c_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 110 | 1.7 | 7.0 | 8.7 |
| 0365 | O2 | 003_cracker_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 173 | 4.2 | 7.3 | 11.5 |
| 0365 | O3 | 065-b_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 144 | 1.7 | 5.3 | 7.0 |
| 0365 | O4 | 009_gelatin_box | under | 成功 | 成功 | 2 | 1 | OK | 2 | 244 | 2.6 | 9.8 | 12.4 |
| 0365 | O5 | 077_rubiks_cube | free | 失敗 | 失敗 | 6 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 0 | 0 | 13.9 | 0.0 | 13.9 |
| 0366 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | no_grasp、clear、no_grasp、clear、no_grasp、clear | 2 | 26 | 14.5 | 4.4 | 18.9 |
| 0366 | O1 | 036_wood_block | free | 成功 | 失敗 | 1 | 6 | clear、no_grasp、clear、no_grasp、clear、no_grasp | 2 | 26 | 14.1 | 2.7 | 16.8 |
| 0366 | O2 | 009_gelatin_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 243 | 3.8 | 9.1 | 12.9 |
| 0366 | O3 | 065-e_cups | free | 失敗 | 成功 | 6 | 1 | OK | 1 | 143 | 1.5 | 6.2 | 7.7 |
| 0366 | O4 | 002_master_chef_can | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 139 | 3.9 | 7.0 | 10.9 |
| 0366 | O5 | 065-b_cups | free | 失敗 | 成功 | 6 | 1 | OK | 1 | 114 | 1.5 | 4.8 | 6.4 |
| 0367 | O0 | 071_nine_hole_peg_test | under | 失敗 | 失敗 | 6 | 6 | no_grasp、clear、not_hold_target、clear、no_grasp、clear | 4 | 198 | 14.8 | 19.0 | 33.8 |
| 0367 | O1 | 004_sugar_box | free | 成功 | 成功 | 2 | 1 | OK | 1 | 28 | 1.6 | 8.1 | 9.8 |
| 0367 | O2 | 036_wood_block | under | 成功 | 成功 | 3 | 2 | clear、OK | 2 | 170 | 4.3 | 7.8 | 12.1 |
| 0367 | O3 | 065-c_cups | free | 成功 | 成功 | 2 | 1 | OK | 1 | 144 | 1.7 | 5.8 | 7.5 |
| 0367 | O4 | 008_pudding_box | under | 成功 | 成功 | 2 | 2 | clear、OK | 2 | 166 | 4.2 | 7.9 | 12.1 |
| 0367 | O5 | 010_potted_meat_can | free | 失敗 | 失敗 | 6 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 0 | 0 | 13.3 | 0.0 | 13.4 |

## g5：SayPlan 式迴圈 + LLM³ 式幾何檢查與逐動作回饋（2026-10-27，commit bab743d）— 驗證 2 場 7 題
規格（使用者 2026-10-27 確認）：pick 關卡 ⓪ 太寬（MAX_W 0.12）/ 找不到可夾高度（table / support）→ ① 夾取姿態 IK → ② 終點姿態（夾爪全開）碰撞
→ ③ RRTConnect（HOME→預備點，10 s × 10）＋笛卡兒下探＋合爪（每 0.05 rad）＋附著後笛卡兒抬起；第一個全通過的候選＝可夾，全部候選/IK 解的關卡結果皆記錄。
回饋（LLM³ 格式，AssassinWS/LLM-TAMP llm_tamp_planner）：每個動作 <動作>(Success | Failed because … | Failed | Not executed)；幾何失敗只回饋
「the end configuration is in collision with object O_z」（目標以外、非支撐物）與「no collision-free trajectory is found」，其餘類別只記錄。新動作 infeasible()。
與 g4 的差異三項：檢查方式、回饋格式、範例 1 的回饋句（同 naive 計畫以新檢查器重產）。檢查器自我測試 8/8。
輸出：`data/eval/llm_label_plan_stkb3_llm3/stkb3_scene0001/`、`data/eval/llm_label_plan_stkb4_llm3/stkb4_scene0201/`。分母 7 題，排除項：無。

| 場景 | 目標 | GT 名 | g5 結果 | g5 生成次數 | g5 t_total s | g4 結果 | g4 生成次數 | g4 t_total s |
|---|---|---|---|---|---|---|---|---|
| stkb3_0001 | O0 | 008_pudding_box | 成功 | 2 | 18.0 | 成功 | 2 | 15.5 |
| stkb3_0001 | O1 | 004_sugar_box | 成功 | 1 | 8.8 | 成功 | 1 | 9.4 |
| stkb3_0001 | O2 | 065-a_cups | 成功 | 1 | 15.6 | 成功 | 1 | 6.0 |
| stkb4_0201 | O0 | 008_pudding_box（被 O1 壓） | **成功** | 3 | 58.4 | 失敗 | 6 | 39.3 |
| stkb4_0201 | O1 | 010_potted_meat_can（在 O0 上） | **成功** | 4 | 48.6 | 失敗 | 6 | 36.7 |
| stkb4_0201 | O2 | 036_wood_block（被 O3 壓） | 成功 | 2 | 16.8 | 成功 | 2 | 10.1 |
| stkb4_0201 | O3 | 007_tuna_fish_can（在 O2 上） | 失敗（6 輪） | 6 | 24.2 | 失敗 | 6 | 19.3 |

- stkb4_0201：O1 on O0、O3 on O2。全在場時 pick(O1) 不可夾，歸因：候選 14 = no_ik 11 + failed 3；failed 的 IK 解：終點碰撞 4（碰 O3 ×4、O2 ×2）、笛卡兒下探失敗 2；
  回饋「pick(O1)(Failed because the end configuration is in collision with object O2, O3; no collision-free trajectory is found)」。
  LLM 改計畫搬走 O3（先嘗試搬 O2 → clear 違規 → 改搬 O3）後，**pick(O1) 在 present=[0,1,2] 下可夾**（short θ60、δ 0.005）→ O0、O1 兩題由 g4 失敗轉為成功（O3 確為擋路物，有反事實數據）。
- stkb4_0201 O3 失敗：第 2–6 輪皆 [pick O3, place O3, pick O2, done]，回饋 (Task: O3 is not held in the gripper)，LLM 未修正（LLM 端）。
- RRTConnect 每次 0.86–1.72 s（23 筆以上皆 < 2 s，未跑滿 10 s 上限）。一次 pick 判定常含多次 RRT：合爪碰桌/支撐物上抬重做時每次重跑 RRT（例 0001 O2 杯子 7 次 RRT、13.8 s）。

## g5 全量：240 題（stkb3/4/5/6，55 場；2026-10-27）
程式：commit bab743d（plan_llava_llm3 / plan_check_llm3 / grasp_llm3 / grasp_oracle_llm3，跑完後未改動）；彙總：`llm_label/summarize_plans_llm3.py --groups 3 4 5 6 --per-task`（commit 2eb2956）。
輸出：`data/eval/llm_label_plan_stkb{3,4,5,6}_llm3/<scene>/plans.json`，55 檔（含上節驗證的 stkb3_0001、stkb4_0201），build_meta 寫入時間 2026-10-27T18:04:47 ~ 20:25:40；
55 檔的 header / examples / example1_feedback / checker / oracle / model / decode / max_rounds / transformers 全部一致（已逐檔比對）。
分母 = 240 題（每個節點一題「拿起 O<i>」）；排除項：無。對照組 g4 = `data/eval/llm_label_plan_stkb{3,4,5,6}_geo_g4`（同 240 題，逐題對到，缺 0）。

### 總表（240 題，依目標類型）
| 目標類型 | 題數 | 第一輪可行 | 規劃成功 | LLM 回答無法完成 | 規劃失敗（6 輪） | g4 規劃成功 |
|---|---|---|---|---|---|---|
| 被壓 | 80 | 6 | 58 | 9 | 13 | 57 |
| 疊在別的物體上 | 80 | 62 | 64 | 2 | 14 | 71 |
| 單獨 | 80 | 58 | 58 | 12 | 10 | 58 |
| ALL | 240 | 126 | **180** | 23 | 37 | **186** |

g4→g5 逐題：成功→成功 176、失敗→失敗 50、**成功→失敗 10**、**失敗→成功 4**（合計 240）。
耗時合計 6626 s（1.84 h）；Σt_gen 1043 s；Σt_check 5579 s（含 oracle / MoveIt）；RRTConnect 1971 次 2250 s；MoveIt 碰撞檢查 21718 次。

### 各組（summarize_plans_llm3 原輸出）
### stkb3（20 場、60 題；排除項：無）
| 目標類型 | 題數 | 第一輪可行 | 規劃成功 | LLM 回答無法完成 | 規劃失敗（6 輪） | 平均生成次數 | t_total 平均 / 最大 s | g4 規劃成功 |
|---|---|---|---|---|---|---|---|---|
| 被壓 | 20 | 2 | 14 | 1 | 5 | 3.00 | 24.8 / 57.7 | 14 |
| 疊在別的物體上 | 20 | 18 | 18 | 0 | 2 | 1.50 | 16.7 / 50.7 | 20 |
| 單獨 | 20 | 14 | 14 | 4 | 2 | 2.10 | 22.6 / 107.8 | 14 |
| ALL | 60 | 34 | 46 | 5 | 9 | 2.20 | 21.3 / 107.8 | 48 |
不可行輪次原因： {'geo': 44, 'symbolic': 22, 'not_hold_target': 10, 'format': 5, 'infeasible': 5} ；g4→g5 逐題： {'成功→成功': 46, '失敗→失敗': 12, '成功→失敗': 2}
耗時合計 1281 s；Σt_gen 248 s；Σt_check 1032 s；RRT 425 次 474 s；MoveIt 檢查 3721

### stkb4（10 場、40 題；排除項：無）
| 目標類型 | 題數 | 第一輪可行 | 規劃成功 | LLM 回答無法完成 | 規劃失敗（6 輪） | 平均生成次數 | t_total 平均 / 最大 s | g4 規劃成功 |
|---|---|---|---|---|---|---|---|---|
| 被壓 | 15 | 2 | 13 | 2 | 0 | 2.20 | 27.4 / 59.0 | 12 |
| 疊在別的物體上 | 15 | 8 | 9 | 1 | 5 | 3.07 | 23.7 / 67.1 | 11 |
| 單獨 | 10 | 5 | 5 | 2 | 3 | 3.10 | 22.4 / 45.9 | 5 |
| ALL | 40 | 15 | 27 | 5 | 8 | 2.75 | 24.7 / 67.1 | 28 |
不可行輪次原因： {'geo': 26, 'symbolic': 21, 'not_hold_target': 20, 'done_position': 6, 'format': 5, 'infeasible': 5} ；g4→g5 逐題： {'成功→成功': 24, '失敗→失敗': 9, '成功→失敗': 4, '失敗→成功': 3}
耗時合計 989 s；Σt_gen 215 s；Σt_check 773 s；RRT 326 次 369 s；MoveIt 檢查 2916

### stkb5（10 場、50 題；排除項：無）
| 目標類型 | 題數 | 第一輪可行 | 規劃成功 | LLM 回答無法完成 | 規劃失敗（6 輪） | 平均生成次數 | t_total 平均 / 最大 s | g4 規劃成功 |
|---|---|---|---|---|---|---|---|---|
| 被壓 | 15 | 0 | 10 | 1 | 4 | 3.20 | 47.7 / 131.1 | 10 |
| 疊在別的物體上 | 15 | 13 | 13 | 0 | 2 | 1.67 | 35.2 / 81.4 | 15 |
| 單獨 | 20 | 15 | 15 | 3 | 2 | 1.95 | 47.6 / 159.7 | 15 |
| ALL | 50 | 28 | 38 | 4 | 8 | 2.24 | 43.9 / 159.7 | 40 |
不可行輪次原因： {'geo': 39, 'symbolic': 17, 'not_hold_target': 10, 'format': 4, 'infeasible': 4} ；g4→g5 逐題： {'成功→成功': 38, '失敗→失敗': 10, '成功→失敗': 2}
耗時合計 2195 s；Σt_gen 211 s；Σt_check 1983 s；RRT 551 次 632 s；MoveIt 檢查 4952

### stkb6（15 場、90 題；排除項：無）
| 目標類型 | 題數 | 第一輪可行 | 規劃成功 | LLM 回答無法完成 | 規劃失敗（6 輪） | 平均生成次數 | t_total 平均 / 最大 s | g4 規劃成功 |
|---|---|---|---|---|---|---|---|---|
| 被壓 | 30 | 2 | 21 | 5 | 4 | 2.73 | 26.4 / 48.3 | 21 |
| 疊在別的物體上 | 30 | 23 | 24 | 1 | 5 | 2.00 | 16.3 / 37.8 | 25 |
| 單獨 | 30 | 24 | 24 | 3 | 3 | 1.80 | 29.3 / 119.0 | 24 |
| ALL | 90 | 49 | 69 | 9 | 12 | 2.18 | 24.0 / 119.0 | 70 |
不可行輪次原因： {'geo': 54, 'symbolic': 30, 'done_position': 24, 'format': 9, 'infeasible': 9, 'not_hold_target': 1} ；g4→g5 逐題： {'成功→成功': 68, '失敗→失敗': 19, '成功→失敗': 2, '失敗→成功': 1}
耗時合計 2161 s；Σt_gen 369 s；Σt_check 1791 s；RRT 669 次 775 s；MoveIt 檢查 6129


### 失敗 60 題的歸因（依該題所有輪次中，目標的 pick 有沒有送到 oracle、結果為何；資料：plans.json 的 oracle_llm）
| 歸因 | 規劃失敗（6 輪） | LLM 回答無法完成 | 合計 |
|---|---|---|---|
| 目標不可夾：只有 too_wide | 22 | 13 | 35 |
| 目標不可夾：too_wide 以外還有其他類別（no_grasp_height_table / no_ik / failed） | 1 | 8 | 9 |
| 目標曾可夾（oracle 回過 graspable） | 9 | 2 | 11 |
| 目標的 pick 從未送到 oracle | 5 | 0 | 5 |
| 合計 | 37 | 23 | 60 |

- **目標曾可夾的 11 題中有 8 題同一模式**（stkb3 0013 O1、0020 O1；stkb4 0200 O1、0201 O3、0202 O1、0204 O1；stkb5 0189 O1、0190 O1；目標都疊在支撐物上）：
  第 1 輪先拿支撐物 → 回饋「pick(O_s)(Failed because violates clear(O_s) because on(O_t,O_s); pick O_t and place it on the table first) …」→
  第 2–6 輪 5 輪完全相同：[pick O_t, place O_t, pick O_s, done]，回饋「… done()(Success)(Task: O_t is not held in the gripper)」，LLM 沒有修正。
  其中 7 題 g4 成功（只有 stkb4 0201 O3 在 g4 也失敗）。g4 同題：第 1 輪 4 題與 g5 相同、4 題直接 [pick O_t, done]；以 stkb3_0020 O1 為例，g4 前兩輪計畫與 g5 完全一樣，
  差在第 2 輪回饋句：g4「step 4: done() is called but the gripper does not hold the target O1 (it holds O0)」，g5「(Task: O1 is not held in the gripper)」，g4 之後改對。
  **待驗證假設**：Task 回饋沒有寫出手上拿著哪個物體，所以 LLM 修不回來（g4/g5 兩版的 prompt 不只這一處不同：還有 infeasible()、範例 1 回饋句、整串回饋格式，目前沒有單獨改這一句的對照實驗）。
- **目標的 pick 從未送到 oracle 的 5 題**（stkb4 0200 O3；stkb6 0176 O3、0177 O3、0364 O3、0367 O5）：6 輪都 done_position（done 出現在中間，例如 [pick O2, done, pick O3, done]），每輪計畫相同。其中 stkb6 0176 O3、0364 O3 是 g4 成功。
- 成功→失敗 10 題 = 上述 8 題模式中的 7 題 + done_position 2 題（stkb6 0176 O3、0364 O3）+ stkb4 0204 O3（symbolic、symbolic、format、infeasible → LLM 回答無法完成）。
- 失敗→成功 4 題：stkb4 0201 O0、O1（幾何回饋點出 O3 擋路，見上節）、stkb4 0202 O3（第 1 輪即可行）、stkb6 0365 O5（g4 為 6 輪 done_position）。
- 「LLM 回答無法完成」23 題中，21 題目標在 oracle 確實不可夾（too_wide 為主）；2 題目標曾可夾（stkb4 0204 O3、stkb6 0363 O5）。

### g5 逐題（全部 240 題，含 g4 對照）
| 組 | 場景 | 目標 | GT 名 | 類型 | g5 結果 | 第一輪可行 | 生成次數 | 各輪結果 | oracle 呼叫 | MoveIt 檢查 | RRT 次數 | RRT s | Σt_gen s | Σt_check s | t_total s | 失敗歸因 | g4 結果 | g4 生成次數 | g4 t_total s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stkb3 | 0001 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 26 | 4 | 4.1 | 3.8 | 14.2 | 18.0 | — | 規劃成功 | 2 | 15.5 |
| stkb3 | 0001 | O1 | 004_sugar_box | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 8 | 1 | 1.1 | 1.4 | 7.4 | 8.8 | — | 規劃成功 | 1 | 9.4 |
| stkb3 | 0001 | O2 | 065-a_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 77 | 7 | 8.6 | 1.4 | 14.1 | 15.6 | — | 規劃成功 | 1 | 6.0 |
| stkb3 | 0002 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 81 | 10 | 10.8 | 3.8 | 19.3 | 23.1 | — | 規劃成功 | 2 | 11.3 |
| stkb3 | 0002 | O1 | 065-e_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 63 | 7 | 8.2 | 1.5 | 13.3 | 14.8 | — | 規劃成功 | 1 | 5.7 |
| stkb3 | 0002 | O2 | 077_rubiks_cube | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 50 | 5 | 5.3 | 1.4 | 9.0 | 10.4 | — | 規劃成功 | 1 | 4.5 |
| stkb3 | 0003 | O0 | 002_master_chef_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 241 | 26 | 27.2 | 3.6 | 52.8 | 56.4 | — | 規劃成功 | 2 | 23.3 |
| stkb3 | 0003 | O1 | 038_padlock | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 236 | 25 | 26.0 | 1.5 | 49.2 | 50.7 | — | 規劃成功 | 1 | 17.9 |
| stkb3 | 0003 | O2 | 019_pitcher_base | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 236 | 25 | 25.8 | 7.3 | 49.6 | 57.0 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 31.3 |
| stkb3 | 0004 | O0 | 002_master_chef_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 59 | 6 | 7.2 | 3.6 | 18.5 | 22.2 | — | 規劃成功 | 2 | 15.2 |
| stkb3 | 0004 | O1 | 065-c_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 52 | 5 | 6.6 | 1.5 | 14.3 | 15.8 | — | 規劃成功 | 1 | 9.4 |
| stkb3 | 0004 | O2 | 042_adjustable_wrench | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 52 | 5 | 5.6 | 8.2 | 14.0 | 22.2 | 目標不可夾：no_grasp_height_table×14、too_wide×2 | 規劃失敗 | 6 | 11.6 |
| stkb3 | 0005 | O0 | 007_tuna_fish_can | 被壓 | 規劃成功 | 是 | 1 | OK | 2 | 112 | 12 | 12.9 | 2.2 | 22.4 | 24.7 | — | 規劃成功 | 1 | 10.1 |
| stkb3 | 0005 | O1 | 065-a_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 77 | 7 | 8.3 | 1.5 | 13.4 | 14.9 | — | 規劃成功 | 1 | 5.6 |
| stkb3 | 0005 | O2 | 038_padlock | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 551 | 60 | 66.3 | 1.5 | 106.4 | 107.8 | — | 規劃成功 | 1 | 27.2 |
| stkb3 | 0006 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 40 | 5 | 6.0 | 12.2 | 11.5 | 23.7 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 20.9 |
| stkb3 | 0006 | O1 | 009_gelatin_box | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 40 | 5 | 5.4 | 1.5 | 9.8 | 11.3 | — | 規劃成功 | 1 | 6.0 |
| stkb3 | 0006 | O2 | 030_fork | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 40 | 5 | 5.7 | 8.2 | 10.9 | 19.1 | 目標不可夾：no_grasp_height_table×14、too_wide×2 | 規劃失敗 | 6 | 19.4 |
| stkb3 | 0007 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 42 | 5 | 6.0 | 12.1 | 13.7 | 25.8 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 20.5 |
| stkb3 | 0007 | O1 | 065-g_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 42 | 5 | 6.1 | 1.5 | 12.5 | 14.0 | — | 規劃成功 | 1 | 7.8 |
| stkb3 | 0007 | O2 | 006_mustard_bottle | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 10 | 1 | 1.1 | 1.4 | 3.1 | 4.6 | — | 規劃成功 | 1 | 4.5 |
| stkb3 | 0008 | O0 | 036_wood_block | 被壓 | 規劃成功 | 是 | 1 | OK | 2 | 83 | 8 | 8.6 | 2.3 | 55.4 | 57.7 | — | 規劃成功 | 1 | 44.6 |
| stkb3 | 0008 | O1 | 065-a_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 77 | 7 | 7.7 | 1.5 | 46.6 | 48.1 | — | 規劃成功 | 1 | 35.6 |
| stkb3 | 0008 | O2 | 015_peach | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 69 | 7 | 9.5 | 1.5 | 48.9 | 50.3 | — | 規劃成功 | 1 | 35.7 |
| stkb3 | 0009 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 68 | 8 | 8.7 | 3.7 | 18.2 | 21.9 | — | 規劃成功 | 2 | 12.8 |
| stkb3 | 0009 | O1 | 061_foam_brick | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 50 | 5 | 5.1 | 1.5 | 10.6 | 12.1 | — | 規劃成功 | 1 | 6.8 |
| stkb3 | 0009 | O2 | 053_mini_soccer_ball | 單獨 | 規劃失敗（6 輪皆不可行） | 否 | 6 | geo、geo、geo、geo、geo、geo | 3 | 50 | 5 | 5.2 | 13.4 | 11.5 | 24.9 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 20.0 |
| stkb3 | 0010 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | geo、symbolic、geo、symbolic、geo、symbolic | 2 | 18 | 3 | 3.3 | 11.5 | 8.4 | 19.9 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 19.6 |
| stkb3 | 0010 | O1 | 025_mug | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 18 | 3 | 3.0 | 1.4 | 7.0 | 8.4 | — | 規劃成功 | 1 | 5.2 |
| stkb3 | 0010 | O2 | 011_banana | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 63 | 7 | 8.1 | 1.5 | 17.9 | 19.4 | — | 規劃成功 | 1 | 10.1 |
| stkb3 | 0011 | O0 | 026_sponge | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 72 | 10 | 10.5 | 3.8 | 18.7 | 22.5 | — | 規劃成功 | 2 | 11.0 |
| stkb3 | 0011 | O1 | 004_sugar_box | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 11 | 1 | 1.2 | 1.5 | 2.7 | 4.2 | — | 規劃成功 | 1 | 3.5 |
| stkb3 | 0011 | O2 | 065-c_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 50 | 5 | 6.1 | 1.5 | 11.9 | 13.4 | — | 規劃成功 | 1 | 7.1 |
| stkb3 | 0012 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 39 | 6 | 6.6 | 3.7 | 12.9 | 16.6 | — | 規劃成功 | 2 | 9.9 |
| stkb3 | 0012 | O1 | 065-h_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 21 | 3 | 3.7 | 1.5 | 6.5 | 8.0 | — | 規劃成功 | 1 | 4.4 |
| stkb3 | 0012 | O2 | 065-f_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 56 | 7 | 8.2 | 1.5 | 13.5 | 15.0 | — | 規劃成功 | 1 | 5.3 |
| stkb3 | 0013 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 55 | 8 | 11.3 | 3.8 | 21.7 | 25.5 | — | 規劃成功 | 2 | 12.8 |
| stkb3 | 0013 | O1 | 007_tuna_fish_can | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 2 | 55 | 8 | 10.5 | 13.7 | 20.1 | 33.8 | 目標曾可夾 | 規劃成功 | 1 | 5.6 |
| stkb3 | 0013 | O2 | 021_bleach_cleanser | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 10 | 1 | 1.0 | 1.4 | 2.9 | 4.3 | — | 規劃成功 | 1 | 3.6 |
| stkb3 | 0014 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 30 | 5 | 5.3 | 12.1 | 10.7 | 22.8 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 18.7 |
| stkb3 | 0014 | O1 | 065-j_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 30 | 5 | 5.4 | 1.5 | 9.7 | 11.2 | — | 規劃成功 | 1 | 5.7 |
| stkb3 | 0014 | O2 | 052_extra_large_clamp | 單獨 | 規劃失敗（6 輪皆不可行） | 否 | 6 | geo、geo、geo、geo、geo、geo | 3 | 30 | 5 | 5.3 | 13.3 | 10.3 | 23.6 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 11.5 |
| stkb3 | 0015 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 23 | 4 | 4.2 | 3.7 | 8.9 | 12.6 | — | 規劃成功 | 2 | 9.1 |
| stkb3 | 0015 | O1 | 002_master_chef_can | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 5 | 1 | 1.1 | 1.5 | 2.6 | 4.1 | — | 規劃成功 | 1 | 3.8 |
| stkb3 | 0015 | O2 | 003_cracker_box | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 29 | 1 | 1.0 | 7.8 | 20.4 | 28.3 | 目標不可夾：failed×12、no_ik×2、too_wide×2 | 規劃失敗 | 6 | 28.6 |
| stkb3 | 0016 | O0 | 009_gelatin_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 103 | 12 | 12.7 | 3.7 | 23.4 | 27.0 | — | 規劃成功 | 2 | 12.4 |
| stkb3 | 0016 | O1 | 065-e_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 63 | 7 | 7.3 | 1.6 | 12.8 | 14.4 | — | 規劃成功 | 1 | 6.0 |
| stkb3 | 0016 | O2 | 065-h_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 35 | 5 | 5.9 | 1.5 | 9.7 | 11.3 | — | 規劃成功 | 1 | 4.6 |
| stkb3 | 0017 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 35 | 5 | 5.8 | 12.5 | 11.2 | 23.6 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 18.1 |
| stkb3 | 0017 | O1 | 065-h_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 35 | 5 | 5.7 | 1.6 | 10.1 | 11.7 | — | 規劃成功 | 1 | 5.5 |
| stkb3 | 0017 | O2 | 025_mug | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 18 | 3 | 3.3 | 1.5 | 6.3 | 7.8 | — | 規劃成功 | 1 | 4.6 |
| stkb3 | 0018 | O0 | 005_tomato_soup_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 86 | 8 | 9.4 | 3.7 | 17.4 | 21.2 | — | 規劃成功 | 2 | 11.4 |
| stkb3 | 0018 | O1 | 065-a_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 77 | 7 | 7.6 | 1.6 | 13.2 | 14.8 | — | 規劃成功 | 1 | 6.0 |
| stkb3 | 0018 | O2 | 036_wood_block | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 6 | 1 | 1.1 | 1.5 | 2.7 | 4.2 | — | 規劃成功 | 1 | 3.5 |
| stkb3 | 0019 | O0 | 071_nine_hole_peg_test | 被壓 | LLM 回答無法完成 | 否 | 4 | symbolic、geo、format、infeasible | 2 | 18 | 3 | 3.3 | 7.0 | 7.3 | 14.3 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 17.4 |
| stkb3 | 0019 | O1 | 025_mug | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 18 | 3 | 3.4 | 1.5 | 6.4 | 7.9 | — | 規劃成功 | 1 | 4.5 |
| stkb3 | 0019 | O2 | 008_pudding_box | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 18 | 3 | 3.2 | 1.5 | 6.0 | 7.5 | — | 規劃成功 | 1 | 4.2 |
| stkb3 | 0020 | O0 | 002_master_chef_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 28 | 4 | 4.1 | 3.7 | 12.5 | 16.2 | — | 規劃成功 | 1 | 11.8 |
| stkb3 | 0020 | O1 | 007_tuna_fish_can | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 2 | 28 | 4 | 4.5 | 12.1 | 12.2 | 24.3 | 目標曾可夾 | 規劃成功 | 3 | 15.2 |
| stkb3 | 0020 | O2 | 054_softball | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 6 | 1 | 1.4 | 1.5 | 3.5 | 4.9 | — | 規劃成功 | 1 | 4.1 |
| stkb4 | 0001 | O0 | 003_cracker_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 79 | 8 | 9.2 | 3.9 | 18.4 | 22.3 | — | 規劃成功 | 2 | 12.5 |
| stkb4 | 0001 | O1 | 065-b_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 7.5 | 1.5 | 13.7 | 15.3 | — | 規劃成功 | 1 | 6.5 |
| stkb4 | 0001 | O2 | 051_large_clamp | 單獨 | 規劃失敗（6 輪皆不可行） | 否 | 6 | geo、geo、geo、geo、geo、geo | 3 | 70 | 7 | 8.0 | 13.6 | 15.1 | 28.7 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 11.6 |
| stkb4 | 0001 | O3 | 021_bleach_cleanser | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 10 | 1 | 1.3 | 1.5 | 3.2 | 4.7 | — | 規劃成功 | 1 | 4.0 |
| stkb4 | 0002 | O0 | 009_gelatin_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 110 | 12 | 15.7 | 3.7 | 36.0 | 39.8 | — | 規劃成功 | 2 | 38.0 |
| stkb4 | 0002 | O1 | 065-b_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 9.0 | 1.6 | 21.1 | 22.7 | — | 規劃成功 | 1 | 24.7 |
| stkb4 | 0002 | O2 | 016_pear | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 63 | 7 | 8.0 | 1.5 | 18.7 | 20.2 | — | 規劃成功 | 1 | 24.6 |
| stkb4 | 0002 | O3 | 019_pitcher_base | 單獨 | 規劃失敗（6 輪皆不可行） | 否 | 6 | geo、geo、geo、geo、geo、geo | 3 | 70 | 7 | 9.5 | 13.1 | 22.5 | 35.6 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 12.1 |
| stkb4 | 0003 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 88 | 10 | 11.0 | 3.6 | 20.7 | 24.3 | — | 規劃成功 | 2 | 12.2 |
| stkb4 | 0003 | O1 | 065-b_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 8.0 | 1.5 | 13.7 | 15.3 | — | 規劃成功 | 1 | 6.3 |
| stkb4 | 0003 | O2 | 029_plate | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 70 | 7 | 7.8 | 7.9 | 14.3 | 22.2 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 19.6 |
| stkb4 | 0003 | O3 | 024_bowl | 單獨 | 規劃失敗（6 輪皆不可行） | 否 | 6 | geo、geo、geo、geo、geo、geo | 3 | 70 | 7 | 7.8 | 13.1 | 14.3 | 27.4 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 23.1 |
| stkb4 | 0004 | O0 | 009_gelatin_box | 被壓 | 規劃成功 | 是 | 1 | OK | 2 | 110 | 12 | 13.5 | 2.3 | 24.3 | 26.6 | — | 規劃成功 | 1 | 10.7 |
| stkb4 | 0004 | O1 | 077_rubiks_cube | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 8.2 | 1.5 | 13.9 | 15.4 | — | 規劃成功 | 1 | 5.9 |
| stkb4 | 0004 | O2 | 043_phillips_screwdriver | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 84 | 7 | 8.1 | 1.5 | 14.5 | 16.0 | — | 規劃成功 | 1 | 6.8 |
| stkb4 | 0004 | O3 | 033_spatula | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 35 | 5 | 5.5 | 1.5 | 9.5 | 10.9 | — | 規劃成功 | 1 | 4.6 |
| stkb4 | 0005 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 68 | 8 | 9.2 | 3.8 | 17.2 | 21.0 | — | 規劃成功 | 1 | 10.0 |
| stkb4 | 0005 | O1 | 061_foam_brick | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 50 | 5 | 5.6 | 1.5 | 9.9 | 11.5 | — | 規劃成功 | 1 | 5.7 |
| stkb4 | 0005 | O2 | 065-i_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 35 | 5 | 6.2 | 1.5 | 10.6 | 12.1 | — | 規劃成功 | 1 | 4.7 |
| stkb4 | 0005 | O3 | 040_large_marker | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 248 | 21 | 22.4 | 7.5 | 38.3 | 45.9 | 目標不可夾：no_grasp_height_table×14、too_wide×2 | 規劃失敗 | 6 | 14.6 |
| stkb4 | 0200 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 是 | 1 | OK | 2 | 26 | 4 | 4.5 | 2.2 | 10.9 | 13.1 | — | 規劃成功 | 1 | 8.9 |
| stkb4 | 0200 | O1 | 036_wood_block | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 2 | 26 | 4 | 4.6 | 13.6 | 9.8 | 23.4 | 目標曾可夾 | 規劃成功 | 3 | 11.7 |
| stkb4 | 0200 | O2 | 071_nine_hole_peg_test | 被壓 | LLM 回答無法完成 | 否 | 4 | symbolic、geo、format、infeasible | 2 | 70 | 7 | 7.7 | 6.8 | 13.4 | 20.2 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 18.1 |
| stkb4 | 0200 | O3 | 010_potted_meat_can | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 0 | 0 | 0 | 0.0 | 11.8 | 0.0 | 11.8 | 目標 pick 未送 oracle | 規劃失敗 | 6 | 22.4 |
| stkb4 | 0201 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 3 | geo、symbolic、OK | 5 | 97 | 16 | 17.0 | 8.9 | 49.5 | 58.4 | — | 規劃失敗 | 6 | 39.3 |
| stkb4 | 0201 | O1 | 010_potted_meat_can | 疊在別的物體上 | 規劃成功 | 否 | 4 | symbolic、geo、symbolic、OK | 3 | 73 | 12 | 13.6 | 8.8 | 39.7 | 48.6 | — | 規劃失敗 | 6 | 36.7 |
| stkb4 | 0201 | O2 | 036_wood_block | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 41 | 6 | 6.6 | 3.6 | 13.2 | 16.8 | — | 規劃成功 | 2 | 10.1 |
| stkb4 | 0201 | O3 | 007_tuna_fish_can | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 2 | 41 | 6 | 6.0 | 11.6 | 12.6 | 24.2 | 目標曾可夾 | 規劃失敗 | 6 | 19.3 |
| stkb4 | 0202 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 23 | 4 | 4.5 | 3.6 | 9.8 | 13.4 | — | 規劃成功 | 1 | 8.1 |
| stkb4 | 0202 | O1 | 002_master_chef_can | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 2 | 23 | 4 | 4.2 | 11.7 | 8.5 | 20.2 | 目標曾可夾 | 規劃成功 | 3 | 11.1 |
| stkb4 | 0202 | O2 | 036_wood_block | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 56 | 6 | 7.0 | 3.9 | 22.3 | 26.2 | — | 規劃成功 | 2 | 21.7 |
| stkb4 | 0202 | O3 | 065-c_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 50 | 5 | 5.6 | 1.5 | 18.9 | 20.3 | — | 規劃失敗 | 6 | 12.6 |
| stkb4 | 0203 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 58 | 8 | 9.2 | 3.6 | 17.5 | 21.2 | — | 規劃成功 | 2 | 12.1 |
| stkb4 | 0203 | O1 | 065-f_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 40 | 5 | 5.8 | 1.5 | 10.2 | 11.7 | — | 規劃成功 | 1 | 6.3 |
| stkb4 | 0203 | O2 | 071_nine_hole_peg_test | 被壓 | LLM 回答無法完成 | 否 | 4 | symbolic、geo、format、infeasible | 2 | 40 | 5 | 5.5 | 6.7 | 10.7 | 17.5 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 18.7 |
| stkb4 | 0203 | O3 | 065-g_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 40 | 5 | 5.6 | 1.4 | 10.6 | 12.0 | — | 規劃成功 | 1 | 6.2 |
| stkb4 | 0204 | O0 | 009_gelatin_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 292 | 30 | 32.3 | 3.6 | 55.4 | 59.0 | — | 規劃成功 | 1 | 18.0 |
| stkb4 | 0204 | O1 | 038_padlock | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 2 | 292 | 30 | 33.6 | 11.6 | 55.5 | 67.1 | 目標曾可夾 | 規劃成功 | 1 | 13.1 |
| stkb4 | 0204 | O2 | 005_tomato_soup_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 44 | 6 | 6.7 | 3.6 | 27.2 | 30.7 | — | 規劃成功 | 2 | 28.2 |
| stkb4 | 0204 | O3 | 065-a_cups | 疊在別的物體上 | LLM 回答無法完成 | 否 | 4 | symbolic、symbolic、format、infeasible | 2 | 44 | 6 | 7.2 | 8.1 | 27.7 | 35.8 | 目標曾可夾 | 規劃成功 | 5 | 35.3 |
| stkb5 | 0001 | O0 | 026_sponge | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 264 | 29 | 31.0 | 3.7 | 61.8 | 65.5 | — | 規劃成功 | 2 | 29.6 |
| stkb5 | 0001 | O1 | 038_padlock | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 203 | 20 | 22.8 | 1.5 | 43.1 | 44.6 | — | 規劃成功 | 1 | 18.3 |
| stkb5 | 0001 | O2 | 065-c_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 50 | 5 | 5.9 | 1.4 | 21.7 | 23.2 | — | 規劃成功 | 1 | 19.7 |
| stkb5 | 0001 | O3 | 032_knife | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 517 | 44 | 48.4 | 8.7 | 91.0 | 99.8 | 目標不可夾：failed×2、no_grasp_height_table×10、no_ik×2、too_wide×2 | 規劃失敗 | 6 | 73.1 |
| stkb5 | 0001 | O4 | 053_mini_soccer_ball | 單獨 | 規劃失敗（6 輪皆不可行） | 否 | 6 | geo、geo、geo、geo、geo、geo | 3 | 203 | 20 | 22.9 | 13.1 | 44.6 | 57.8 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 78.8 |
| stkb5 | 0002 | O0 | 071_nine_hole_peg_test | 被壓 | LLM 回答無法完成 | 否 | 4 | symbolic、geo、format、infeasible | 2 | 309 | 43 | 48.7 | 7.4 | 81.7 | 89.2 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 33.2 |
| stkb5 | 0002 | O1 | 050_medium_clamp | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 309 | 43 | 48.8 | 1.5 | 80.0 | 81.4 | — | 規劃成功 | 1 | 19.4 |
| stkb5 | 0002 | O2 | 006_mustard_bottle | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 10 | 1 | 1.0 | 1.5 | 2.8 | 4.3 | — | 規劃成功 | 1 | 3.9 |
| stkb5 | 0002 | O3 | 029_plate | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 309 | 43 | 48.5 | 9.0 | 80.6 | 89.6 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 41.5 |
| stkb5 | 0002 | O4 | 025_mug | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 20 | 3 | 3.3 | 1.5 | 8.3 | 9.7 | — | 規劃成功 | 1 | 6.3 |
| stkb5 | 0003 | O0 | 002_master_chef_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 109 | 12 | 13.6 | 3.6 | 79.5 | 83.1 | — | 規劃成功 | 2 | 50.8 |
| stkb5 | 0003 | O1 | 077_rubiks_cube | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 94 | 9 | 10.3 | 1.5 | 53.5 | 55.1 | — | 規劃成功 | 1 | 38.0 |
| stkb5 | 0003 | O2 | 055_baseball | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 40 | 5 | 6.0 | 1.5 | 31.3 | 32.8 | — | 規劃成功 | 1 | 24.5 |
| stkb5 | 0003 | O3 | 040_large_marker | 單獨 | 規劃失敗（6 輪皆不可行） | 否 | 6 | geo、geo、geo、geo、geo、geo | 3 | 305 | 24 | 30.6 | 12.2 | 147.5 | 159.7 | 目標不可夾：no_grasp_height_table×14、too_wide×2 | 規劃失敗 | 6 | 113.2 |
| stkb5 | 0003 | O4 | 014_lemon | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 7.9 | 1.5 | 45.1 | 46.6 | — | 規劃成功 | 1 | 36.3 |
| stkb5 | 0004 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 79 | 10 | 10.8 | 12.1 | 22.8 | 34.9 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 23.6 |
| stkb5 | 0004 | O1 | 026_sponge | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 79 | 10 | 10.9 | 1.5 | 21.2 | 22.7 | — | 規劃成功 | 1 | 10.2 |
| stkb5 | 0004 | O2 | 061_foam_brick | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 44 | 5 | 5.4 | 1.5 | 16.1 | 17.6 | — | 規劃成功 | 1 | 11.3 |
| stkb5 | 0004 | O3 | 007_tuna_fish_can | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 35 | 5 | 5.6 | 1.5 | 10.4 | 11.8 | — | 規劃成功 | 1 | 5.3 |
| stkb5 | 0004 | O4 | 065-j_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 30 | 5 | 5.4 | 1.5 | 10.2 | 11.7 | — | 規劃成功 | 1 | 5.0 |
| stkb5 | 0005 | O0 | 002_master_chef_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 55 | 6 | 6.5 | 3.6 | 60.8 | 64.4 | — | 規劃成功 | 2 | 55.0 |
| stkb5 | 0005 | O1 | 065-c_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 50 | 5 | 5.3 | 1.6 | 47.1 | 48.7 | — | 規劃成功 | 1 | 39.8 |
| stkb5 | 0005 | O2 | 013_apple | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 56 | 7 | 7.8 | 1.5 | 56.2 | 57.7 | — | 規劃成功 | 1 | 44.2 |
| stkb5 | 0005 | O3 | 017_orange | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 56 | 7 | 7.8 | 1.5 | 60.2 | 61.7 | — | 規劃成功 | 1 | 50.2 |
| stkb5 | 0005 | O4 | 038_padlock | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 81 | 9 | 10.5 | 1.4 | 89.9 | 91.4 | — | 規劃成功 | 1 | 77.2 |
| stkb5 | 0189 | O0 | 036_wood_block | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 17 | 2 | 2.2 | 3.7 | 32.0 | 35.7 | — | 規劃成功 | 1 | 31.6 |
| stkb5 | 0189 | O1 | 005_tomato_soup_can | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 2 | 17 | 2 | 2.2 | 13.7 | 30.2 | 44.0 | 目標曾可夾 | 規劃成功 | 1 | 17.1 |
| stkb5 | 0189 | O2 | 009_gelatin_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 117 | 12 | 14.3 | 3.7 | 127.5 | 131.1 | — | 規劃成功 | 2 | 104.8 |
| stkb5 | 0189 | O3 | 065-a_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 77 | 7 | 7.7 | 1.5 | 74.5 | 76.1 | — | 規劃成功 | 1 | 60.0 |
| stkb5 | 0189 | O4 | 057_racquetball | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 14.3 | 1.5 | 80.0 | 81.5 | — | 規劃成功 | 1 | 60.8 |
| stkb5 | 0190 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 23 | 4 | 4.5 | 3.7 | 10.3 | 14.0 | — | 規劃成功 | 2 | 10.5 |
| stkb5 | 0190 | O1 | 002_master_chef_can | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 2 | 23 | 4 | 4.4 | 13.6 | 9.3 | 22.9 | 目標曾可夾 | 規劃成功 | 3 | 11.9 |
| stkb5 | 0190 | O2 | 007_tuna_fish_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 105 | 12 | 14.3 | 3.7 | 24.5 | 28.2 | — | 規劃成功 | 2 | 12.5 |
| stkb5 | 0190 | O3 | 065-c_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 8.2 | 1.5 | 14.2 | 15.7 | — | 規劃成功 | 1 | 6.6 |
| stkb5 | 0190 | O4 | 031_spoon | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 250 | 23 | 26.2 | 7.6 | 48.6 | 56.2 | 目標不可夾：failed×2、no_grasp_height_table×8、no_ik×4、too_wide×2 | 規劃失敗 | 6 | 33.4 |
| stkb5 | 0191 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 70 | 7 | 8.3 | 12.0 | 16.5 | 28.6 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 30.5 |
| stkb5 | 0191 | O1 | 065-c_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 8.3 | 1.5 | 14.4 | 16.0 | — | 規劃成功 | 1 | 6.8 |
| stkb5 | 0191 | O2 | 036_wood_block | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 69 | 8 | 8.7 | 3.7 | 17.9 | 21.6 | — | 規劃成功 | 2 | 12.8 |
| stkb5 | 0191 | O3 | 065-d_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 63 | 7 | 7.5 | 1.5 | 15.1 | 16.6 | — | 規劃成功 | 1 | 8.6 |
| stkb5 | 0191 | O4 | 003_cracker_box | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 9 | 1 | 1.2 | 1.5 | 3.0 | 4.5 | — | 規劃成功 | 1 | 3.7 |
| stkb5 | 0192 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 115 | 14 | 16.6 | 12.1 | 48.5 | 60.6 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 72.9 |
| stkb5 | 0192 | O1 | 050_medium_clamp | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 115 | 14 | 16.8 | 1.5 | 47.2 | 48.7 | — | 規劃成功 | 1 | 25.2 |
| stkb5 | 0192 | O2 | 002_master_chef_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 45 | 6 | 6.6 | 3.6 | 19.0 | 22.6 | — | 規劃成功 | 2 | 23.7 |
| stkb5 | 0192 | O3 | 065-f_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 40 | 5 | 5.4 | 1.5 | 14.9 | 16.3 | — | 規劃成功 | 1 | 27.0 |
| stkb5 | 0192 | O4 | 016_pear | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 63 | 7 | 7.7 | 1.4 | 20.8 | 22.2 | — | 規劃成功 | 1 | 27.3 |
| stkb5 | 0193 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 45 | 5 | 5.7 | 12.0 | 12.4 | 24.4 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 20.3 |
| stkb5 | 0193 | O1 | 065-d_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 45 | 5 | 5.6 | 1.5 | 10.9 | 12.4 | — | 規劃成功 | 1 | 6.9 |
| stkb5 | 0193 | O2 | 002_master_chef_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 16 | 2 | 2.5 | 3.6 | 8.4 | 12.1 | — | 規劃成功 | 2 | 11.0 |
| stkb5 | 0193 | O3 | 005_tomato_soup_can | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 11 | 1 | 1.2 | 1.5 | 5.2 | 6.7 | — | 規劃成功 | 1 | 6.5 |
| stkb5 | 0193 | O4 | 065-j_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 30 | 5 | 5.9 | 1.5 | 10.3 | 11.8 | — | 規劃成功 | 1 | 4.9 |
| stkb6 | 0001 | O0 | 077_rubiks_cube | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 127 | 12 | 13.9 | 3.8 | 27.1 | 31.0 | — | 規劃成功 | 2 | 15.3 |
| stkb6 | 0001 | O1 | 065-a_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 77 | 7 | 7.4 | 1.5 | 13.8 | 15.4 | — | 規劃成功 | 1 | 6.4 |
| stkb6 | 0001 | O2 | 030_fork | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 77 | 7 | 7.4 | 8.3 | 15.3 | 23.6 | 目標不可夾：no_grasp_height_table×14、too_wide×2 | 規劃失敗 | 6 | 20.6 |
| stkb6 | 0001 | O3 | 024_bowl | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 77 | 7 | 7.9 | 7.8 | 15.8 | 23.6 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 20.7 |
| stkb6 | 0001 | O4 | 065-b_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 7.7 | 1.5 | 14.3 | 15.7 | — | 規劃成功 | 1 | 6.4 |
| stkb6 | 0001 | O5 | 006_mustard_bottle | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 10 | 1 | 1.2 | 1.5 | 3.3 | 4.7 | — | 規劃成功 | 1 | 4.0 |
| stkb6 | 0002 | O0 | 003_cracker_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 69 | 6 | 7.2 | 3.7 | 44.6 | 48.3 | — | 規劃成功 | 2 | 40.7 |
| stkb6 | 0002 | O1 | 065-b_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 56 | 5 | 6.2 | 1.5 | 36.2 | 37.8 | — | 規劃成功 | 1 | 27.9 |
| stkb6 | 0002 | O2 | 065-f_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 56 | 7 | 10.7 | 1.5 | 41.2 | 42.7 | — | 規劃成功 | 1 | 29.2 |
| stkb6 | 0002 | O3 | 077_rubiks_cube | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 50 | 5 | 7.6 | 1.5 | 34.1 | 35.6 | — | 規劃成功 | 1 | 34.5 |
| stkb6 | 0002 | O4 | 016_pear | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 63 | 7 | 9.0 | 1.4 | 34.3 | 35.7 | — | 規劃成功 | 1 | 28.5 |
| stkb6 | 0002 | O5 | 025_mug | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 18 | 3 | 3.2 | 1.5 | 15.3 | 16.8 | — | 規劃成功 | 1 | 14.1 |
| stkb6 | 0003 | O0 | 071_nine_hole_peg_test | 被壓 | LLM 回答無法完成 | 否 | 4 | symbolic、geo、format、infeasible | 2 | 23 | 3 | 3.5 | 6.8 | 12.5 | 19.3 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 23.3 |
| stkb6 | 0003 | O1 | 007_tuna_fish_can | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 23 | 3 | 3.6 | 1.4 | 10.2 | 11.7 | — | 規劃成功 | 1 | 7.8 |
| stkb6 | 0003 | O2 | 036_wood_block | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 6 | 1 | 1.3 | 1.5 | 4.2 | 5.7 | — | 規劃成功 | 1 | 5.0 |
| stkb6 | 0003 | O3 | 026_sponge | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 68 | 9 | 11.1 | 1.5 | 23.2 | 24.7 | — | 規劃成功 | 1 | 12.0 |
| stkb6 | 0003 | O4 | 014_lemon | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 10.9 | 1.5 | 19.6 | 21.0 | — | 規劃成功 | 1 | 10.4 |
| stkb6 | 0003 | O5 | 005_tomato_soup_can | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 9 | 1 | 1.4 | 1.4 | 4.5 | 6.0 | — | 規劃成功 | 1 | 5.0 |
| stkb6 | 0004 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 58 | 8 | 10.2 | 3.6 | 23.8 | 27.4 | — | 規劃成功 | 2 | 17.3 |
| stkb6 | 0004 | O1 | 009_gelatin_box | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 40 | 5 | 5.8 | 1.5 | 13.3 | 14.8 | — | 規劃成功 | 1 | 8.9 |
| stkb6 | 0004 | O2 | 004_sugar_box | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 6 | 1 | 1.4 | 1.5 | 9.8 | 11.3 | — | 規劃成功 | 1 | 11.7 |
| stkb6 | 0004 | O3 | 056_tennis_ball | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 45 | 5 | 5.2 | 1.5 | 11.7 | 13.2 | — | 規劃成功 | 1 | 8.8 |
| stkb6 | 0004 | O4 | 050_medium_clamp | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 308 | 40 | 48.1 | 1.5 | 91.6 | 93.0 | — | 規劃成功 | 1 | 38.7 |
| stkb6 | 0004 | O5 | 019_pitcher_base | 單獨 | 規劃失敗（6 輪皆不可行） | 否 | 6 | geo、geo、geo、geo、geo、geo | 3 | 40 | 5 | 6.2 | 15.1 | 15.7 | 30.8 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 81.8 |
| stkb6 | 0005 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 70 | 10 | 11.7 | 3.6 | 33.5 | 37.1 | — | 規劃成功 | 2 | 43.6 |
| stkb6 | 0005 | O1 | 065-g_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 40 | 5 | 5.7 | 1.5 | 17.6 | 19.2 | — | 規劃成功 | 1 | 27.8 |
| stkb6 | 0005 | O2 | 054_softball | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 6 | 1 | 1.0 | 1.5 | 9.6 | 11.1 | — | 規劃成功 | 1 | 14.1 |
| stkb6 | 0005 | O3 | 044_flat_screwdriver | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 180 | 15 | 16.7 | 1.5 | 41.8 | 43.2 | — | 規劃成功 | 1 | 57.6 |
| stkb6 | 0005 | O4 | 018_plum | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 7.6 | 1.5 | 20.1 | 21.6 | — | 規劃成功 | 1 | 28.4 |
| stkb6 | 0005 | O5 | 052_extra_large_clamp | 單獨 | 規劃失敗（6 輪皆不可行） | 否 | 6 | geo、geo、geo、geo、geo、geo | 3 | 40 | 5 | 6.1 | 15.1 | 20.5 | 35.6 | 目標不可夾：too_wide×4 | 規劃失敗 | 6 | 12.6 |
| stkb6 | 0175 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 88 | 10 | 10.8 | 3.6 | 22.7 | 26.3 | — | 規劃成功 | 2 | 14.6 |
| stkb6 | 0175 | O1 | 065-c_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 8.1 | 1.5 | 15.0 | 16.5 | — | 規劃成功 | 1 | 7.7 |
| stkb6 | 0175 | O2 | 071_nine_hole_peg_test | 被壓 | LLM 回答無法完成 | 否 | 4 | symbolic、geo、format、infeasible | 2 | 77 | 7 | 8.5 | 6.8 | 17.3 | 24.1 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 21.8 |
| stkb6 | 0175 | O3 | 065-a_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 77 | 7 | 8.0 | 1.4 | 15.9 | 17.4 | — | 規劃成功 | 1 | 8.4 |
| stkb6 | 0175 | O4 | 012_strawberry | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 99 | 9 | 10.4 | 1.5 | 18.2 | 19.7 | — | 規劃成功 | 1 | 7.3 |
| stkb6 | 0175 | O5 | 031_spoon | 單獨 | LLM 回答無法完成 | 否 | 4 | geo、geo、format、infeasible | 3 | 246 | 23 | 26.5 | 8.5 | 50.9 | 59.5 | 目標不可夾：no_grasp_height_table×6、no_ik×8、too_wide×2 | 規劃失敗 | 6 | 35.8 |
| stkb6 | 0176 | O0 | 071_nine_hole_peg_test | 被壓 | LLM 回答無法完成 | 否 | 3 | geo、format、infeasible | 2 | 35 | 5 | 5.4 | 5.3 | 14.7 | 20.0 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 25.1 |
| stkb6 | 0176 | O1 | 065-i_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 35 | 5 | 5.6 | 1.5 | 12.5 | 14.0 | — | 規劃成功 | 1 | 8.4 |
| stkb6 | 0176 | O2 | 009_gelatin_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 110 | 12 | 13.9 | 3.6 | 26.6 | 30.2 | — | 規劃成功 | 2 | 14.4 |
| stkb6 | 0176 | O3 | 061_foam_brick | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 0 | 0 | 0 | 0.0 | 11.8 | 0.0 | 11.8 | 目標 pick 未送 oracle | 規劃成功 | 5 | 21.4 |
| stkb6 | 0176 | O4 | 053_mini_soccer_ball | 單獨 | 規劃失敗（6 輪皆不可行） | 否 | 6 | geo、geo、geo、geo、geo、symbolic | 8 | 145 | 17 | 19.2 | 20.8 | 41.8 | 62.6 | 目標不可夾：too_wide×8 | 規劃失敗 | 6 | 25.6 |
| stkb6 | 0176 | O5 | 025_mug | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 18 | 3 | 3.6 | 1.4 | 7.8 | 9.2 | — | 規劃成功 | 1 | 6.0 |
| stkb6 | 0177 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 18 | 3 | 3.2 | 12.0 | 10.8 | 22.8 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 21.6 |
| stkb6 | 0177 | O1 | 008_pudding_box | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 18 | 3 | 3.2 | 1.4 | 8.5 | 9.9 | — | 規劃成功 | 1 | 6.8 |
| stkb6 | 0177 | O2 | 002_master_chef_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 28 | 4 | 4.3 | 3.6 | 19.8 | 23.4 | — | 規劃成功 | 2 | 21.7 |
| stkb6 | 0177 | O3 | 007_tuna_fish_can | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 0 | 0 | 0 | 0.0 | 11.9 | 0.0 | 11.9 | 目標 pick 未送 oracle | 規劃失敗 | 6 | 12.1 |
| stkb6 | 0177 | O4 | 056_tennis_ball | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 45 | 5 | 5.6 | 1.4 | 11.7 | 13.2 | — | 規劃成功 | 1 | 6.2 |
| stkb6 | 0177 | O5 | 065-b_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 7.8 | 1.5 | 17.1 | 18.5 | — | 規劃成功 | 1 | 8.1 |
| stkb6 | 0178 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 45 | 5 | 5.4 | 12.0 | 16.9 | 28.9 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 21.6 |
| stkb6 | 0178 | O1 | 065-d_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 45 | 5 | 5.6 | 1.5 | 14.8 | 16.3 | — | 規劃成功 | 1 | 8.4 |
| stkb6 | 0178 | O2 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 88 | 10 | 10.8 | 3.6 | 26.4 | 30.0 | — | 規劃成功 | 2 | 15.5 |
| stkb6 | 0178 | O3 | 065-b_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 7.8 | 1.4 | 18.9 | 20.4 | — | 規劃成功 | 1 | 9.3 |
| stkb6 | 0178 | O4 | 014_lemon | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 8.1 | 1.5 | 19.5 | 21.0 | — | 規劃成功 | 1 | 11.6 |
| stkb6 | 0178 | O5 | 065-a_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 77 | 7 | 7.5 | 1.5 | 17.6 | 19.1 | — | 規劃成功 | 1 | 8.9 |
| stkb6 | 0179 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 20 | 3 | 2.9 | 12.0 | 15.8 | 27.8 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 20.4 |
| stkb6 | 0179 | O1 | 002_master_chef_can | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 20 | 3 | 3.2 | 1.4 | 14.3 | 15.7 | — | 規劃成功 | 1 | 8.1 |
| stkb6 | 0179 | O2 | 026_sponge | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 138 | 16 | 17.6 | 3.6 | 30.2 | 33.8 | — | 規劃成功 | 2 | 10.9 |
| stkb6 | 0179 | O3 | 061_foam_brick | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 8.1 | 1.5 | 13.9 | 15.3 | — | 規劃成功 | 1 | 5.1 |
| stkb6 | 0179 | O4 | 038_padlock | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 596 | 62 | 71.4 | 1.4 | 117.6 | 119.0 | — | 規劃成功 | 1 | 26.1 |
| stkb6 | 0179 | O5 | 065-i_cups | 單獨 | 規劃成功 | 是 | 1 | OK | 1 | 35 | 5 | 7.4 | 1.4 | 20.9 | 22.3 | — | 規劃成功 | 1 | 17.0 |
| stkb6 | 0363 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 24 | 4 | 4.1 | 3.6 | 11.0 | 14.6 | — | 規劃成功 | 2 | 10.0 |
| stkb6 | 0363 | O1 | 036_wood_block | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 6 | 1 | 1.1 | 1.5 | 3.0 | 4.4 | — | 規劃成功 | 1 | 3.6 |
| stkb6 | 0363 | O2 | 026_sponge | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 72 | 9 | 10.8 | 3.6 | 20.8 | 24.4 | — | 規劃成功 | 2 | 11.2 |
| stkb6 | 0363 | O3 | 004_sugar_box | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 11 | 1 | 0.9 | 1.4 | 3.2 | 4.7 | — | 規劃成功 | 1 | 4.1 |
| stkb6 | 0363 | O4 | 071_nine_hole_peg_test | 被壓 | LLM 回答無法完成 | 否 | 4 | symbolic、geo、format、infeasible | 2 | 18 | 3 | 3.5 | 6.8 | 7.8 | 14.6 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 15.9 |
| stkb6 | 0363 | O5 | 025_mug | 疊在別的物體上 | LLM 回答無法完成 | 否 | 4 | symbolic、geo、format、infeasible | 2 | 18 | 3 | 3.3 | 7.2 | 7.5 | 14.7 | 目標曾可夾 | 規劃失敗 | 6 | 19.6 |
| stkb6 | 0364 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 是 | 1 | OK | 2 | 81 | 10 | 10.9 | 2.1 | 21.7 | 23.8 | — | 規劃成功 | 1 | 10.4 |
| stkb6 | 0364 | O1 | 065-e_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 63 | 7 | 8.1 | 1.5 | 14.2 | 15.7 | — | 規劃成功 | 1 | 5.8 |
| stkb6 | 0364 | O2 | 009_gelatin_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 112 | 12 | 12.9 | 3.6 | 27.9 | 31.5 | — | 規劃成功 | 2 | 15.0 |
| stkb6 | 0364 | O3 | 061_foam_brick | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 0 | 0 | 0 | 0.0 | 11.8 | 0.0 | 11.8 | 目標 pick 未送 oracle | 規劃成功 | 5 | 21.4 |
| stkb6 | 0364 | O4 | 007_tuna_fish_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 105 | 12 | 13.5 | 3.6 | 23.7 | 27.3 | — | 規劃成功 | 2 | 10.1 |
| stkb6 | 0364 | O5 | 065-c_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 7.7 | 1.5 | 13.5 | 14.9 | — | 規劃成功 | 1 | 5.1 |
| stkb6 | 0365 | O0 | 008_pudding_box | 被壓 | 規劃成功 | 是 | 1 | OK | 2 | 128 | 12 | 13.9 | 2.3 | 38.6 | 40.8 | — | 規劃成功 | 1 | 22.8 |
| stkb6 | 0365 | O1 | 065-c_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 114 | 11 | 13.2 | 1.5 | 28.1 | 29.6 | — | 規劃成功 | 1 | 8.7 |
| stkb6 | 0365 | O2 | 003_cracker_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 79 | 8 | 9.2 | 3.6 | 17.4 | 21.0 | — | 規劃成功 | 2 | 11.5 |
| stkb6 | 0365 | O3 | 065-b_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 8.0 | 1.4 | 14.5 | 16.0 | — | 規劃成功 | 1 | 7.0 |
| stkb6 | 0365 | O4 | 009_gelatin_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 110 | 12 | 13.6 | 3.6 | 26.0 | 29.6 | — | 規劃成功 | 1 | 12.4 |
| stkb6 | 0365 | O5 | 077_rubiks_cube | 疊在別的物體上 | 規劃成功 | 否 | 3 | symbolic、not_hold_target、OK | 2 | 110 | 12 | 13.5 | 6.0 | 25.8 | 31.8 | — | 規劃失敗 | 6 | 13.9 |
| stkb6 | 0366 | O0 | 071_nine_hole_peg_test | 被壓 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 6 | 1 | 1.2 | 12.0 | 5.3 | 17.2 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 18.9 |
| stkb6 | 0366 | O1 | 036_wood_block | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | symbolic、geo、geo、geo、geo、geo | 2 | 6 | 1 | 0.9 | 12.7 | 3.4 | 16.1 | 目標曾可夾 | 規劃失敗 | 6 | 16.8 |
| stkb6 | 0366 | O2 | 009_gelatin_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 103 | 12 | 14.5 | 3.6 | 25.8 | 29.4 | — | 規劃成功 | 2 | 12.9 |
| stkb6 | 0366 | O3 | 065-e_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 63 | 7 | 8.4 | 1.5 | 15.4 | 16.9 | — | 規劃成功 | 1 | 7.7 |
| stkb6 | 0366 | O4 | 002_master_chef_can | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 117 | 12 | 13.8 | 3.6 | 27.8 | 31.4 | — | 規劃成功 | 2 | 10.9 |
| stkb6 | 0366 | O5 | 065-b_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 112 | 11 | 13.5 | 1.5 | 25.6 | 27.1 | — | 規劃成功 | 1 | 6.4 |
| stkb6 | 0367 | O0 | 071_nine_hole_peg_test | 被壓 | LLM 回答無法完成 | 否 | 3 | geo、format、infeasible | 2 | 6 | 1 | 1.2 | 5.3 | 9.7 | 15.0 | 目標不可夾：too_wide×2 | 規劃失敗 | 6 | 33.8 |
| stkb6 | 0367 | O1 | 004_sugar_box | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 6 | 1 | 0.9 | 1.4 | 7.3 | 8.7 | — | 規劃成功 | 1 | 9.8 |
| stkb6 | 0367 | O2 | 036_wood_block | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 76 | 8 | 8.8 | 3.6 | 17.4 | 21.0 | — | 規劃成功 | 2 | 12.1 |
| stkb6 | 0367 | O3 | 065-c_cups | 疊在別的物體上 | 規劃成功 | 是 | 1 | OK | 1 | 70 | 7 | 7.9 | 1.4 | 14.7 | 16.1 | — | 規劃成功 | 1 | 7.5 |
| stkb6 | 0367 | O4 | 008_pudding_box | 被壓 | 規劃成功 | 否 | 2 | symbolic、OK | 2 | 68 | 8 | 8.9 | 3.6 | 17.4 | 21.1 | — | 規劃成功 | 2 | 12.1 |
| stkb6 | 0367 | O5 | 010_potted_meat_can | 疊在別的物體上 | 規劃失敗（6 輪皆不可行） | 否 | 6 | done_position、done_position、done_position、done_position、done_position、done_position | 0 | 0 | 0 | 0.0 | 11.4 | 0.0 | 11.4 | 目標 pick 未送 oracle | 規劃失敗 | 6 | 13.4 |

## g6 / g7 小子集：8 場 32 題（2026-10-27/28）
子集＝g5「目標曾可夾卻失敗」8 題模式所在的 8 場（stkb3 0013、0020；stkb4 0200、0201、0202、0204；stkb5 0189、0190），全部節點共 32 題；排除項：無。
- **g6**（commit 250f87a，使用者 2026-10-27 選 A）：唯一變因＝clear 違規回饋拿掉解法提示（「; pick O_z and place it on the table first」）；範例 1 回饋句跟著重產。
  提示句來源：plan/plan_check_schema.md §4 範例「請先 remove(B)」（只設想抓的就是目標；LLM 抓錯支撐物時提示叫 LLM 把目標放到桌上）；SayPlan、LLM³ 回饋皆不附解法。
  輸出 `data/eval/llm_label_plan_stkb{3,4,5}_g6/`；8 檔 build_meta 與 g5 只差 examples（範例 1 回饋句 1 處）、example1_feedback、checker；第一輪 prompt 與 g5 diff 只差該行。
- **g7**（commit 99a9c5a，使用者 2026-10-28：名稱 under、定義 "Object is located under <object>"、基底 g6）：唯一變因＝場景圖在下面的物體加 under(O<z>)
  （under(O<z>) ⟺ GT on[z][x]=1；HEADER Environment State 加 "under(<object>): Object is located under <object>"；SayPlan 與 plan/ 規格皆無此狀態，屬自訂）。
  輸出 `data/eval/llm_label_plan_stkb{3,4,5}_g7/`；第一輪 prompt 與 g6 diff 只差 HEADER 一行、兩範例場景圖、測試場景圖（抽 3 場 12 題核對）。

| 版本 | 32 題規劃成功 | 8 題（★）規劃成功 |
|---|---|---|
| g5 | 20 | 0 |
| g6 | 21 | 2 |
| g7 | 22 | 7 |

逐題轉移：g5→g6 成→成 19、敗→成 2、成→敗 1、敗→敗 10；g6→g7 成→成 17、敗→成 5、成→敗 4、敗→敗 6。

- g6：8 題中 6 題仍失敗；其中 5 題第 2 輪 chain_of_thought 與範例 1 第二次 Planner 逐字相同（「the feedback says O1 is ontop_of O0 -> pick O1 and place it on the table first -> then pick O0 -> O0 is held -> done」，這 5 題剛好也是 O1 on O0），
  第 3 輪起計畫不變；stkb4_0201 O3 第 3 輪起 chain_of_thought 為「the feedback says the task is completed」（把 done()(Success) 讀成完成）。
  g6 轉失敗的 stkb4_0201 O1：g5 第 3 輪提示點名擋路的 O3 → 第 4 輪成功；g6 無提示，第 4 輪搬 O3 後拿 O2（非目標）。
- g7：8 題中 7 題成功，皆第 1 輪即可行（chain_of_thought 為範例 2 句型「the task is to pick up O1 -> nothing is ontop_of O1 -> pick O1 -> …」）；stkb4_0201 O3 → LLM 回答無法完成。
  g7 轉失敗 4 題：
  - 杯子疊在別的物體上 3 題（stkb4_0202 O3、stkb5_0189 O3、stkb5_0190 O3）：第 1 輪 chain_of_thought 皆「the task is to pick up O3 -> O2 is under O3 -> pick O2 -> O2 is held -> pick O3 …」，
    計畫 [pick O2, pick O3, done]（先拿下面的 O2）；第 2 輪 [pick O3, place O3, pick O2, pick O3, done] → gripper_empty；之後 1 題 infeasible、2 題連 4 輪 JSON 不合法
    （輸出 `{"action": "pick", "target": "O3", "infeasible"}`）。
  - stkb4_0201 O0（被壓）：第 1 輪 [pick O1, pick O0]（漏 place）→ 幾何回饋 O2、O3 → 之後搬 O3、O2、拿 O1，6 輪內未完成。
  **待驗證假設**：under 讓 LLM 在目標疊在上面時把「X is under O_t」讀成要先拿 X（3 題杯子題第 1 輪皆如此）；目前只有這 3 題，未做對照。

### 逐題（32 題）
| 場景 | 目標 | GT 名 | 類型 | 8 題 | g5（生成次數） | g6（生成次數） | g7（生成次數） | g6 各輪 | g7 各輪 | g6 t_total s | g7 t_total s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stkb3_0013 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | symbolic、OK | 26.4 | 25.6 |
| stkb3_0013 | O1 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 成功（1） | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | OK | 34.8 | 10.0 |
| stkb3_0013 | O2 | 021_bleach_cleanser | 單獨 |  | 成功（1） | 成功（1） | 成功（1） | OK | OK | 4.4 | 4.4 |
| stkb3_0020 | O0 | 002_master_chef_can | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | symbolic、OK | 17.1 | 16.5 |
| stkb3_0020 | O1 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 成功（1） | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | OK | 27.3 | 10.9 |
| stkb3_0020 | O2 | 054_softball | 單獨 |  | 成功（1） | 成功（1） | 成功（1） | OK | OK | 4.9 | 5.0 |
| stkb4_0200 | O0 | 008_pudding_box | 被壓 |  | 成功（1） | 成功（1） | 成功（1） | OK | OK | 14.1 | 13.4 |
| stkb4_0200 | O1 | 036_wood_block | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 成功（1） | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | OK | 24.6 | 5.1 |
| stkb4_0200 | O2 | 071_nine_hole_peg_test | 被壓 |  | 無法完成（4） | 無法完成（4） | 失敗（6） | symbolic、geo、format、infeasible | geo、geo、geo、geo、geo、geo | 21.8 | 28.2 |
| stkb4_0200 | O3 | 010_potted_meat_can | 疊在別的物體上 |  | 失敗（6） | 無法完成（3） | 失敗（6） | symbolic、geo、infeasible | symbolic、geo、symbolic、not_hold_target、not_hold_target、not_hold_target | 20.9 | 25.5 |
| stkb4_0201 | O0 | 008_pudding_box | 被壓 |  | 成功（3） | 成功（3） | 失敗（6） | geo、symbolic、OK | geo、symbolic、symbolic、not_hold_target、not_hold_target、not_hold_target | 62.8 | 60.2 |
| stkb4_0201 | O1 | 010_potted_meat_can | 疊在別的物體上 |  | 成功（4） | 失敗（6） | 失敗（6） | symbolic、geo、symbolic、not_hold_target、not_hold_target、not_hold_target | geo、symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 45.2 | 41.7 |
| stkb4_0201 | O2 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | symbolic、OK | OK | 18.3 | 15.4 |
| stkb4_0201 | O3 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 無法完成（4） | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | symbolic、symbolic、format、infeasible | 26.0 | 21.1 |
| stkb4_0202 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | symbolic、OK | 14.0 | 13.2 |
| stkb4_0202 | O1 | 002_master_chef_can | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 成功（1） | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | OK | 23.9 | 4.2 |
| stkb4_0202 | O2 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | symbolic、OK | 26.8 | 26.1 |
| stkb4_0202 | O3 | 065-c_cups | 疊在別的物體上 |  | 成功（1） | 成功（1） | 無法完成（4） | OK | symbolic、symbolic、format、infeasible | 20.8 | 29.6 |
| stkb4_0204 | O0 | 009_gelatin_box | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | symbolic、OK | OK | 62.3 | 58.0 |
| stkb4_0204 | O1 | 038_padlock | 疊在別的物體上 | ★ | 失敗（6） | 成功（5） | 成功（1） | symbolic、not_hold_target、symbolic、symbolic、OK | OK | 66.4 | 46.7 |
| stkb4_0204 | O2 | 005_tomato_soup_can | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | symbolic、OK | OK | 32.3 | 29.3 |
| stkb4_0204 | O3 | 065-a_cups | 疊在別的物體上 |  | 無法完成（4） | 失敗（6） | 無法完成（4） | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | symbolic、symbolic、format、infeasible | 40.7 | 35.3 |
| stkb5_0189 | O0 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | symbolic、OK | OK | 36.9 | 34.0 |
| stkb5_0189 | O1 | 005_tomato_soup_can | 疊在別的物體上 | ★ | 失敗（6） | 成功（1） | 成功（1） | OK | OK | 18.5 | 17.8 |
| stkb5_0189 | O2 | 009_gelatin_box | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | symbolic、OK | OK | 134.3 | 128.4 |
| stkb5_0189 | O3 | 065-a_cups | 疊在別的物體上 |  | 成功（1） | 成功（1） | 失敗（6） | OK | symbolic、symbolic、JSON、JSON、JSON、JSON | 77.3 | 138.6 |
| stkb5_0189 | O4 | 057_racquetball | 單獨 |  | 成功（1） | 成功（1） | 成功（1） | OK | OK | 82.4 | 79.4 |
| stkb5_0190 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | symbolic、OK | 15.4 | 14.1 |
| stkb5_0190 | O1 | 002_master_chef_can | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 成功（1） | symbolic、not_hold_target、not_hold_target、not_hold_target、not_hold_target、not_hold_target | OK | 23.7 | 4.3 |
| stkb5_0190 | O2 | 007_tuna_fish_can | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | symbolic、OK | 29.2 | 27.6 |
| stkb5_0190 | O3 | 065-c_cups | 疊在別的物體上 |  | 成功（1） | 成功（1） | 失敗（6） | OK | symbolic、symbolic、JSON、JSON、JSON、JSON | 15.4 | 36.9 |
| stkb5_0190 | O4 | 031_spoon | 單獨 |  | 無法完成（4） | 無法完成（4） | 失敗（6） | geo、geo、format、infeasible | geo、geo、geo、geo、geo、geo | 58.4 | 60.3 |

## g8 小子集：重新規劃輸入改 LLM³ 式 trace（8 場 32 題，2026-10-28；commit dad59f4）
規格（使用者 2026-10-28「先用 LLM³」「都照建議」）：基底 g7。唯一變因＝重新規劃輸入：g5–g7 為多輪對話累加 LLM 原文（含 chain_of_thought）+ 回饋
（plan_llava.py 2026-10-11 我設計的流程，差異表 D2；SayPlan 原文為「only the Feedback component gets updated」、LLM³ 為每輪重組單一 prompt）；
g8 每輪重組單一 user 訊息，場景圖後加 "The trace is: " + 之前各輪回饋句（每行 "Plan: …"，最多 5 筆，LLM³ trace_size 5；不放 LLM 推理，LLM³ 的 Reason 行為註解掉）；
無歷史寫 "No previous plan"。與 LLM³ 差異：格式/JSON/done 位置錯誤也照樣以回饋句放入 trace。
跟著變：HEADER 首句後加 "You will be given the trace of generated plans that lead to failure."（LLM³ 範本首句）；範例 1 改為第 2 輪的樣子
（拿掉 naive Planner 與 Feedback 行，改 trace 一行 + Planner 正解 + Plan Verified）；範例 2 加 "The trace is: No previous plan"。
一致性：stkb3_0013 三題第一輪與 g7 diff 只差上述四處；帶 2 筆 trace 的輸入為單一 user 訊息、不含推理。輸出 `data/eval/llm_label_plan_stkb{3,4,5}_g8/`。分母 32，排除項：無。

| 版本 | 32 題成功 | 8 題（★）成功 | 被壓 14 題成功 | 疊在別的物體上 14 題成功 | 單獨 4 題成功 |
|---|---|---|---|---|---|
| g5 | 20 | 0 | 13 | 4 | 3 |
| g6 | 21 | 2 | 13 | 5 | 3 |
| g7 | 22 | 7 | 12 | 7 | 3 |
| g8 | 18 | 8 | **2** | 13 | 3 |

g7→g8 逐題：成→成 12、敗→成 6、成→敗 10、敗→敗 4。

- 被壓 14 題中 12 題失敗（g7 為 2 題失敗），各輪皆 symbolic。g8 有重新規劃的 20 題中，10 題 6 輪原文逐字相同（9 題為被壓，例 stkb3_0013 O0：
  6 輪皆「the task is to pick up O0 -> nothing is ontop_of O0 -> pick O0 -> O0 is held -> done」、reasoning「I will generate a task plan using the scene graph」，
  trace 0→5 筆、輸入 971→1093 token，輸出不變；場景圖有 under(O1) 仍寫 nothing is ontop_of O0）。
  其餘被壓失敗題有改計畫但漏 place：例 stkb4_0201 O2、0202 O2 第 2–6 輪 [pick O3, pick O2, done] → gripper_empty 違規。
- 疊在別的物體上 14 題成功 13（g7 7）：8 題模式全成功；g7 的杯子 3 題轉成功（第 1 輪或第 3 輪）。
- **待驗證假設**：(1) trace 放在整段 prompt 最後、無獨立訊息，此 8B 4-bit 模型多數情況未依其改計畫；(2) 範例 1 改寫後不再示範「naive 計畫 → 回饋 → 改正」，
  被壓題第 1 輪照範例 2 句型（nothing is ontop_of）輸出 [pick 目標, done]。皆無對照。
- 文獻 LLM 對照（原文）：SayPlan GPT-4（另 GPT-3.5），固定 prompt ≈3900 token；LLM³ GPT-4 Turbo（程式 gpt-4-0125-preview），未報 token；
  Text2Motion text-davinci-003 / code-davinci-002，未報 token；三者參數量皆未公開。我們：LLaVA-NeXT llama3 8B、bnb 4-bit，輸入 971–1847 token。

### 逐題（32 題）
| 場景 | 目標 | GT 名 | 類型 | 8 題 | g5（生成次數） | g6 | g7 | g8 | g8 各輪 | g8 各輪原文全相同 | g8 t_total s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stkb3_0013 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 是 | 9.2 |
| stkb3_0013 | O1 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 成功（1） | 成功（1） | OK | — | 10.4 |
| stkb3_0013 | O2 | 021_bleach_cleanser | 單獨 |  | 成功（1） | 成功（1） | 成功（1） | 成功（1） | OK | — | 4.5 |
| stkb3_0020 | O0 | 002_master_chef_can | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 是 | 8.7 |
| stkb3_0020 | O1 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 成功（1） | 成功（1） | OK | — | 11.3 |
| stkb3_0020 | O2 | 054_softball | 單獨 |  | 成功（1） | 成功（1） | 成功（1） | 成功（1） | OK | — | 4.5 |
| stkb4_0200 | O0 | 008_pudding_box | 被壓 |  | 成功（1） | 成功（1） | 成功（1） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 是 | 8.8 |
| stkb4_0200 | O1 | 036_wood_block | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 成功（1） | 成功（1） | OK | — | 6.5 |
| stkb4_0200 | O2 | 071_nine_hole_peg_test | 被壓 |  | 無法完成（4） | 無法完成（4） | 失敗（6） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 否 | 24.1 |
| stkb4_0200 | O3 | 010_potted_meat_can | 疊在別的物體上 |  | 失敗（6） | 無法完成（3） | 失敗（6） | 成功（3） | symbolic、symbolic、OK | 否 | 18.3 |
| stkb4_0201 | O0 | 008_pudding_box | 被壓 |  | 成功（3） | 成功（3） | 失敗（6） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 是 | 8.6 |
| stkb4_0201 | O1 | 010_potted_meat_can | 疊在別的物體上 |  | 成功（4） | 失敗（6） | 失敗（6） | 失敗（6） | geo、symbolic、symbolic、symbolic、symbolic、symbolic | 否 | 39.8 |
| stkb4_0201 | O2 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 否 | 20.7 |
| stkb4_0201 | O3 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 無法完成（4） | 成功（3） | symbolic、symbolic、OK | 否 | 15.3 |
| stkb4_0202 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 是 | 8.6 |
| stkb4_0202 | O1 | 002_master_chef_can | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 成功（1） | 成功（1） | OK | — | 5.3 |
| stkb4_0202 | O2 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 否 | 28.9 |
| stkb4_0202 | O3 | 065-c_cups | 疊在別的物體上 |  | 成功（1） | 成功（1） | 無法完成（4） | 成功（3） | symbolic、symbolic、OK | 否 | 24.2 |
| stkb4_0204 | O0 | 009_gelatin_box | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 是 | 8.6 |
| stkb4_0204 | O1 | 038_padlock | 疊在別的物體上 | ★ | 失敗（6） | 成功（5） | 成功（1） | 成功（1） | OK | — | 48.3 |
| stkb4_0204 | O2 | 005_tomato_soup_can | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | 成功（1） | OK | — | 29.1 |
| stkb4_0204 | O3 | 065-a_cups | 疊在別的物體上 |  | 無法完成（4） | 失敗（6） | 無法完成（4） | 成功（5） | symbolic、symbolic、symbolic、symbolic、OK | 否 | 28.4 |
| stkb5_0189 | O0 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 是 | 8.9 |
| stkb5_0189 | O1 | 005_tomato_soup_can | 疊在別的物體上 | ★ | 失敗（6） | 成功（1） | 成功（1） | 成功（1） | OK | — | 19.5 |
| stkb5_0189 | O2 | 009_gelatin_box | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 是 | 8.7 |
| stkb5_0189 | O3 | 065-a_cups | 疊在別的物體上 |  | 成功（1） | 成功（1） | 失敗（6） | 成功（1） | OK | — | 75.2 |
| stkb5_0189 | O4 | 057_racquetball | 單獨 |  | 成功（1） | 成功（1） | 成功（1） | 成功（1） | OK | — | 79.9 |
| stkb5_0190 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 是 | 8.7 |
| stkb5_0190 | O1 | 002_master_chef_can | 疊在別的物體上 | ★ | 失敗（6） | 失敗（6） | 成功（1） | 成功（1） | OK | — | 5.4 |
| stkb5_0190 | O2 | 007_tuna_fish_can | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | 否 | 27.4 |
| stkb5_0190 | O3 | 065-c_cups | 疊在別的物體上 |  | 成功（1） | 成功（1） | 失敗（6） | 成功（3） | symbolic、symbolic、OK | 否 | 18.9 |
| stkb5_0190 | O4 | 031_spoon | 單獨 |  | 無法完成（4） | 無法完成（4） | 失敗（6） | 失敗（6） | geo、geo、geo、geo、geo、geo | 是 | 25.9 |

## g9 診斷：輸出加 environment_before / environment_after（Wake et al. 2023），8 場 32 題 × 兩基底（2026-10-28；commit 2fedd60）
規格（使用者 2026-10-28 確認）：依 Wake et al. 2023（arXiv 2304.03893）§III-D / Fig. 5，輸出在 plan 後加 "environment_before"、"environment_after"
（整份計畫執行前/後的場景圖，格式同輸入；state 用 ontop_of / under / inside_hand；放到桌上 → []）。用途只作診斷（Wake：「help the user debug whether
ChatGPT correctly processes the input information」）；我們的重新規劃中上一輪計畫未執行，environment_after 不是下一輪的世界狀態。
範例 Planner 行補兩欄位（literal_sim 推演）；檢查器與回饋不讀。g9a＝基底 g7（對話累加），g9b＝基底 g8（LLM³ trace）。
輸出 `data/eval/llm_label_plan_stkb{3,4,5}_g9a/`、`_g9b/`；16 檔寫入、0 錯誤。分母各 32 題；排除項：無。
一致性：stkb4_0201 四題第一輪與基底 diff 只差 HEADER 兩行 + 範例 Planner 行的兩欄位。

| 版本 | 32 題成功 | 8 題（★） | 被壓 14 | 疊在別的物體上 14 | 單獨 4 | 與基底逐題 |
|---|---|---|---|---|---|---|
| g7 | 22 | 7 | 12 | 7 | 3 | — |
| g9a（g7 + env） | 22 | 7 | 12 | 7 | 3 | 成→成 21、敗→成 1、成→敗 1、敗→敗 9 |
| g8 | 18 | 8 | 2 | 13 | 3 | — |
| g9b（g8 + env） | 25 | 8 | 12 | 10 | 3 | 成→成 15、敗→成 10、成→敗 3、敗→敗 4 |

（g9b 被壓 2→12：prompt 改變後第一輪輸出改變；與 env 欄位內容的因果未驗證。）

輸出格式：
- 環境欄位括號錯誤：LLM 在 environment_before 後多一個 "}"，JSON 物件提前結束、environment_after 落在物件外（g9a 45/88 輪、g9b 47/79 輪）；
  plan 在前，計畫解析不受影響。診斷改以原文 '"environment_after":' 後的物件擷取（g9a 87/88、g9b 79/79 輪取得）。
- g9b 34/79 輪輸出達 MAX_NEW 800：JSON 後接著寫 "Scene Graph Simulator: Plan Verified"（照範例結尾）一直寫到上限；計畫解析不受影響。
- environment_before 與輸入場景圖相同：g9a 76/88、g9b 79/79（以 raw_decode 取得者計）。

LLM 寫的 environment_after vs literal_sim（忽略前置條件照字面推演；分母＝有計畫且取得 environment_after 的輪）：

| | g9a（87 輪） | g9b（79 輪） |
|---|---|---|
| 手上物體一致 | 52 | 70 |
| ontop_of 一致 | 30 | 21 |
| under 一致 | 49 | 39 |
| 三者全一致 | 20 | 17 |
| 計畫有連續兩個 pick 的輪 | 23 | 18 |
| ↳ LLM 寫手上 2 個 inside_hand | **15** | **14** |
| ↳ LLM 寫手上 1 個 | 8 | 4 |
| clear 違規輪（pick 了上面還壓著東西的 X） | 14 | 31 |
| ↳ LLM 寫 X inside_hand | 11 | 28 |
| ↳ LLM 仍寫上面物體 ontop_of(X) | 5 | 1 |

- 連續兩個 pick：多數輪 LLM 在 environment_after 明寫兩個物體同時 inside_hand（例 g9b stkb4_0201 O1：[pick O3, pick O1, done] → O1、O3 皆 inside_hand）。
  即它知道手上會有兩個物體，但沒有把「pick 只在夾爪空時可行」套用上去。
- clear 違規：多數輪 LLM 寫被拿的 X inside_hand、上面的物體變 []（例 stkb3_0020 O0：[pick O0, done] → O0 inside_hand、O1 []），
  即它設想上面的物體會自己離開 X；g9a 有 5 輪明寫 X inside_hand 同時 O_z 仍 ontop_of(X)。
- 範例 2 照抄：environment_after 與範例 2 的 O0–O2 狀態逐字相同但計畫不同，g9a、g9b 各 1 輪（例 stkb3_0013 O0 r1：計畫拿 O0，env 寫 O1 inside_hand）。
- **待驗證假設**：失敗主要不是「不知道手上拿什麼」，而是不套用 pick 的前置條件（夾爪須空、上面須無物體）。目前只有本診斷的描述統計，無對照。

## g10：符號違規回饋改用 HEADER 用語，8 場 32 題 × 兩基底（2026-10-28；commit 49cd45c）
規格（使用者 2026-10-28 確認）：回饋中 prompt 未定義的謂詞名稱（gripper_empty、clear、in_gripper；HEADER 與範例皆未定義 gripper_empty，clear 只出現在範例 1 回饋句）
改為 HEADER pick 定義的用語：「the gripper holds O_h」「O_z is ontop_of X」「the gripper holds nothing」。範例 1 回饋句跟著重產。
g10a＝g9a 基底、g10b＝g9b 基底；第一輪 prompt 與 g9 只差範例 1 回饋句一行（stkb4_0201 四題核對）。檢查器自我測試 8/8。
輸出 `data/eval/llm_label_plan_stkb{3,4,5}_g10a/`、`_g10b/`；16 檔、0 錯誤。分母各 32；排除項：無。

| 版本 | 32 題成功 | 8 題（★） | 被壓 14 | 疊在別的物體上 14 | 單獨 4 | 與基底逐題 |
|---|---|---|---|---|---|---|
| g9a | 22 | 7 | 12 | 7 | 3 | — |
| g10a | 21 | 5 | 13 | 5 | 3 | 成→成 20、敗→成 1（stkb4_0202 O0）、成→敗 2（stkb4_0202 O1、0204 O1）、敗→敗 9 |
| g9b | 25 | 8 | 12 | 10 | 3 | — |
| g10b | 26 | 8 | 12 | 11 | 3 | 成→成 25、敗→成 1（stkb4_0204 O3）、成→敗 0、敗→敗 6 |

收到 pick 失敗回饋後下一輪的反應（分母＝回饋次數，只計還有下一輪者）：

| 版本 | 夾爪有東西：次數 / 下一輪計畫逐字不變 / 下一輪可行 | 上面壓著：次數 / 逐字不變 / 可行 |
|---|---|---|
| g9a | 14 / 13 / 0 | 14 / 0 / 6 |
| g10a | 21 / 20 / 0 | 12 / 0 / 6 |
| g9b | 4 / 4 / 0 | 28 / 11 / 12 |
| g10b | 4 / 3 / 0 | 26 / 12 / 12 |

- 「回饋用了未定義的謂詞名稱所以夾爪回饋無效」此假設**不成立**：改成 HEADER 用語後，夾爪回饋 25 次（g10a+g10b）下一輪可行仍為 0。
- 夾爪違規輪的分類（g9a/g9b/g10a/g10b；以檢查器 fail_step 定位失敗的 pick；全部發生在「目標疊在別的物體上」的題）：

  | 情況 | g9a | g10a | g9b | g10b |
  |---|---|---|---|---|
  | A. 先把目標 pick+place、拿起目標的支撐物、再回頭 pick 目標（範例 1 模式） | 12 輪 | 15 輪 | 0 | 0 |
  | B. 第 1 輪就先 pick 一個非支撐、與目標無關的物體，再 pick 目標 | 6 輪 | 12 輪 | 5 輪 | 4 輪 |

  - A（stkb4_0201 O3、0202 O3、0204 O1、0204 O3）：正解是直接 pick 目標；且即使先 place 支撐物，回頭 pick 已 place 的目標也會被檢查器
    「已放到桌上的物體不能再拿起」規則擋下（plan_check_geo 2026-10-22 起的實作限制：place 後物體自 MoveIt 場景移除）。
    **更正**：先前以 stkb4_0201 O3（chain_of_thought「... but the gripper holds O2 -> pick O3 again」）作為「讀懂原因但推不出 place」的例子不恰當，此題屬 A。
  - B（stkb4_0201 O1、0202 O1）：例 g10a stkb4_0201 O1 六輪皆 [pick O3, pick O1, done]、回饋皆「pick(O1)(Failed because the gripper holds O3)」；
    中間補 place O3 即可行，LLM 一次都沒補。第 1 輪為何先拿 O3：無資料。
- 回饋只說原因、不給解法（g6 起 clear 也不給解法；夾爪違規自 g1 起就從未給解法）。**待驗證假設**（僅 B 類支持）：此模型能讀到違規原因，但不會自行推出補救動作（place）。

## 決定：重新規劃採「每輪新開」（2026-10-28，使用者）
重新規劃的輸入方式定為每輪重新組成單一 user 訊息（LLM³ `prompt_llm`：每次 `messages = [{"role": "user", "content": prompt}]`；SayPlan：每輪只更新 Feedback 欄位）。
g5–g7、g9a、g10a 的「對話累加 LLM 原文」為 2026-10-11 自行設計、無文獻依據，不再作主線。主線＝g10b 系列（g8 trace + under + environment 欄位 + HEADER 用語回饋）。
g10b 8 場 32 題失敗 6 題：
- 目標本身不可夾（oracle 目標全候選失敗）：stkb4_0200 O2（too_wide ×2）、stkb5_0190 O4（no_grasp_height_table 4、no_ik 2、failed 1、too_wide 1）——回饋只寫 (Failed) 或 no collision-free trajectory，LLM 6 輪未回答 infeasible。
- 需先搬開幾何擋路物：stkb4_0201 O0（第 2 輪 pick O1 被回饋碰 O2、O3）、stkb4_0201 O1（[pick O3, pick O1] 夾爪違規，B 類）。
- 杯子疊在上面、先拿支撐物：stkb4_0202 O3、stkb5_0190 O3（[pick O2, pick O3, done] 重複）。

## g11：依論文 6 項（8 場 32 題，2026-10-28；commit 1bd2e8b）
規格（使用者 2026-10-28 依論文決定）：基底 g10b。1 幾何回饋加 no_ik（LLM³ 原句）；2 too_wide / 找不到可夾高度給原因（自訂句）；3 pick 時手上有東西自動放下
（LLM³ pb_env.pick release_gripper）、HEADER pick 定義改寫；4 拿掉 under（SayPlan、LLM³ 皆無）；5 放下的物體留在場景可再拿起、空位自動算
（自訂：原姿態降到桌面 z=0、2 cm 網格、xy 凸包距其他物體 ≥ 2 cm、離目前 xy 最近、搜尋半徑 0.30 m；place 手臂運動不檢查）；6 拿掉 infeasible（SayPlan、LLM³ 皆無）。
程式 plan_check_g11 / plan_llava_g11 / exec/grasp_oracle_g11（grasp_llm3 不改）。自我測試 11/11。第一輪 prompt 與 g10b diff 只差 HEADER（pick 定義、under、infeasible）、場景圖、範例 environment。
輸出 `data/eval/llm_label_plan_stkb{3,4,5}_g11/`；8 檔、0 錯誤。分母 32；排除項：無。**6 項同時改，結果無法逐項歸因。**

| 版本 | 32 題成功 | 8 題（★） | 被壓 14 | 疊在別的物體上 14 | 單獨 4 |
|---|---|---|---|---|---|
| g10b | 26 | 8 | 12 | 11 | 3 |
| g11 | 22 | 7 | 11 | 8 | 3 |

g10b→g11 逐題：成→成 22、成→敗 4、敗→敗 6、敗→成 0。g11 可行計畫中用到「自動放下（連續 pick）」0 次、「放下後再拿」0 次。
- 轉失敗 4 題：
  - stkb4_0200 O3、stkb4_0201 O3、stkb5_0189 O3（目標疊在 O2 上）：6 輪皆先 pick O2（支撐物）→「O3 is ontop_of O2」；第 1 輪 chain_of_thought 寫「O2 is ontop_of O3」（方向讀反），
    第 2 輪寫「O3 is ontop_of O2」（方向對）但計畫仍先 pick O2。g10b（有 under）此 3 題皆第 1 輪成功。
  - stkb4_0204 O2（被壓）：第 2–6 輪 [pick O3, place O3, pick O2, done]，pick(O2) 回饋「no IK solution exists for the grasping pose; no collision-free trajectory is found」。
    oracle 紀錄：O3 放下的空位為 xy 平移 (−0.08, −0.02) m、與其他物體凸包距離 0.020 m（即緊鄰 O2）；此時 O2 候選 no_ik 12、failed 2（no_path:cartesian_lift 4）。
    g10b 同計畫（O3 自場景移除）O2 可夾（short、θ60、h−）。兩次 grasp 請求唯一差別為 O3 是否在 O2 旁 2 cm 處。
    → 自訂空位規則「離原位最近」把放下物體放在緊鄰其他物體處，造成計畫正確但幾何不可行；LLM 無法指定落點。
- 仍失敗 6 題同 g10b：stkb4_0200 O2（太寬）、stkb5_0190 O4（湯匙）、stkb4_0201 O0、O1（O3 擋路）、stkb4_0202 O3、stkb5_0190 O3（杯子）。

### 逐題（32 題）
| 場景 | 目標 | GT 名 | 類型 | 8 題 | g10b（生成次數） | g11（生成次數） | g11 各輪 | g11 t_total s |
|---|---|---|---|---|---|---|---|---|
| stkb3_0013 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | symbolic、OK | 25.6 |
| stkb3_0013 | O1 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 成功（1） | 成功（3） | symbolic、symbolic、OK | 21.0 |
| stkb3_0013 | O2 | 021_bleach_cleanser | 單獨 |  | 成功（1） | 成功（1） | OK | 7.0 |
| stkb3_0020 | O0 | 002_master_chef_can | 被壓 |  | 成功（2） | 成功（2） | symbolic、OK | 22.0 |
| stkb3_0020 | O1 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 成功（1） | 成功（4） | symbolic、symbolic、symbolic、OK | 26.5 |
| stkb3_0020 | O2 | 054_softball | 單獨 |  | 成功（1） | 成功（1） | OK | 7.2 |
| stkb4_0200 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（1） | OK | 24.1 |
| stkb4_0200 | O1 | 036_wood_block | 疊在別的物體上 | ★ | 成功（1） | 成功（3） | symbolic、symbolic、OK | 26.5 |
| stkb4_0200 | O2 | 071_nine_hole_peg_test | 被壓 |  | 失敗（6） | 失敗（6） | symbolic、geo、geo、symbolic、geo、symbolic | 52.3 |
| stkb4_0200 | O3 | 010_potted_meat_can | 疊在別的物體上 |  | 成功（1） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 38.0 |
| stkb4_0201 | O0 | 008_pudding_box | 被壓 |  | 失敗（6） | 失敗（6） | symbolic、geo、geo、symbolic、geo、symbolic | 64.0 |
| stkb4_0201 | O1 | 010_potted_meat_can | 疊在別的物體上 |  | 失敗（6） | 失敗（6） | symbolic、symbolic、geo、symbolic、geo、geo | 62.0 |
| stkb4_0201 | O2 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | symbolic、OK | 31.5 |
| stkb4_0201 | O3 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 成功（1） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 32.3 |
| stkb4_0202 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | symbolic、OK | 19.4 |
| stkb4_0202 | O1 | 002_master_chef_can | 疊在別的物體上 | ★ | 成功（1） | 成功（3） | symbolic、symbolic、OK | 17.6 |
| stkb4_0202 | O2 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | symbolic、OK | 32.3 |
| stkb4_0202 | O3 | 065-c_cups | 疊在別的物體上 |  | 失敗（6） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 30.9 |
| stkb4_0204 | O0 | 009_gelatin_box | 被壓 |  | 成功（2） | 成功（2） | symbolic、OK | 64.5 |
| stkb4_0204 | O1 | 038_padlock | 疊在別的物體上 | ★ | 成功（1） | 成功（4） | symbolic、symbolic、symbolic、OK | 68.0 |
| stkb4_0204 | O2 | 005_tomato_soup_can | 被壓 |  | 成功（2） | 失敗（6） | symbolic、geo、geo、geo、geo、geo | 72.1 |
| stkb4_0204 | O3 | 065-a_cups | 疊在別的物體上 |  | 成功（1） | 成功（1） | OK | 77.3 |
| stkb5_0189 | O0 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | symbolic、OK | 118.9 |
| stkb5_0189 | O1 | 005_tomato_soup_can | 疊在別的物體上 | ★ | 成功（1） | 成功（1） | OK | 21.9 |
| stkb5_0189 | O2 | 009_gelatin_box | 被壓 |  | 成功（2） | 成功（2） | symbolic、OK | 123.9 |
| stkb5_0189 | O3 | 065-a_cups | 疊在別的物體上 |  | 成功（1） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 33.5 |
| stkb5_0189 | O4 | 057_racquetball | 單獨 |  | 成功（1） | 成功（1） | OK | 83.8 |
| stkb5_0190 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | symbolic、OK | 22.1 |
| stkb5_0190 | O1 | 002_master_chef_can | 疊在別的物體上 | ★ | 成功（1） | 成功（1） | OK | 8.0 |
| stkb5_0190 | O2 | 007_tuna_fish_can | 被壓 |  | 成功（2） | 成功（2） | symbolic、OK | 36.2 |
| stkb5_0190 | O3 | 065-c_cups | 疊在別的物體上 |  | 失敗（6） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 34.2 |
| stkb5_0190 | O4 | 031_spoon | 單獨 |  | 失敗（6） | 失敗（6） | geo、not_hold_target、not_hold_target、geo、geo、geo | 56.8 |

## g12：空位改工作空間球內離其他物體最遠＋恢復 under（8 場 32 題，2026-10-28；commit 06c1c96）
規格（使用者 2026-10-28）：基底 g11。1 空位：放下後重心在工作空間球（世界 (0.35,0,0)、r 0.35 m；PIPELINE.md，拍攝流程範圍、未以 IK 驗證可達）內的 2 cm 網格點中，
取 xy 凸包與其他物體最小距離最大者（需 ≥ 2 cm）（exec/grasp_oracle_g12.py；自訂）。最初「目前 xy 半徑 0.30 m 內最遠」版實測把 stkb3_0001 O1 推到 +0.30 m、再拿起無 IK 解，
使用者改選工作空間球。2 恢復 under（偏離論文，使用者決定保留）。其餘同 g11。
一致性：第一輪 prompt 與 g11 diff 只多 HEADER under 行與場景圖/範例 environment 的 under；場景圖與 g10b 逐字相同。開跑前實測 6 例（含 stkb4_0204 [pick O3, place O3, pick O2]、
3 例放下後再拿）皆可行。輸出 `data/eval/llm_label_plan_stkb{3,4,5}_g12/`；8 檔、0 錯誤。分母 32；排除項：無。2 項同時改，無法逐項歸因。

| 版本 | 32 題成功 | 8 題（★） | 被壓 14 | 疊在別的物體上 14 | 單獨 4 |
|---|---|---|---|---|---|
| g10b | 26 | 8 | 12 | 11 | 3 |
| g11 | 22 | 7 | 11 | 8 | 3 |
| g12 | 25 | 7 | 12 | 10 | 3 |

g10b→g12 逐題：成→成 23、敗→成 2、成→敗 3、敗→敗 4。g12 空位 14 次，放下後重心距球心 0.333–0.350 m（皆在球邊緣）；找不到空位 0 次。
可行計畫中用到「自動放下」0 次、「放下後再拿」0 次。
- 轉成功：stkb4_0201 O1（第 1 輪幾何回饋含碰 O2、O3 → 第 2 輪 [pick O3, place O3, pick O1, done] 可行；O3 放到遠處）、stkb5_0190 O3（第 1 輪 [pick O3, done]）。
- 轉失敗：stkb4_0200 O3、stkb4_0201 O3、stkb4_0204 O3（目標疊在 O2 上）：6 輪皆 [pick O2, pick O3, done]；第 1 輪 chain_of_thought「O2 is under O3 -> pick O2」，
  第 2 輪起「O3 is ontop_of O2 -> pick O2」，回饋「O3 is ontop_of O2」未改計畫。g10b 此 3 題第 1 輪即成功（g10b 與 g12 第一輪 prompt 另差 HEADER pick 定義、infeasible、
  範例 environment）；同型失敗見 g7 杯子 3 題。

### 逐題（32 題）
| 場景 | 目標 | GT 名 | 類型 | 8 題 | g10b（生成次數） | g11 | g12 | g12 各輪 | g12 t_total s |
|---|---|---|---|---|---|---|---|---|---|
| stkb3_0013 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | 30.0 |
| stkb3_0013 | O1 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 成功（1） | 成功（3） | 成功（1） | OK | 12.6 |
| stkb3_0013 | O2 | 021_bleach_cleanser | 單獨 |  | 成功（1） | 成功（1） | 成功（1） | OK | 6.8 |
| stkb3_0020 | O0 | 002_master_chef_can | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | 21.8 |
| stkb3_0020 | O1 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 成功（1） | 成功（4） | 成功（1） | OK | 12.6 |
| stkb3_0020 | O2 | 054_softball | 單獨 |  | 成功（1） | 成功（1） | 成功（1） | OK | 16.0 |
| stkb4_0200 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（1） | 成功（1） | OK | 24.3 |
| stkb4_0200 | O1 | 036_wood_block | 疊在別的物體上 | ★ | 成功（1） | 成功（3） | 成功（1） | OK | 8.7 |
| stkb4_0200 | O2 | 071_nine_hole_peg_test | 被壓 |  | 失敗（6） | 失敗（6） | 失敗（6） | geo、geo、geo、geo、geo、geo | 54.1 |
| stkb4_0200 | O3 | 010_potted_meat_can | 疊在別的物體上 |  | 成功（1） | 失敗（6） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 69.4 |
| stkb4_0201 | O0 | 008_pudding_box | 被壓 |  | 失敗（6） | 失敗（6） | 失敗（6） | geo、geo、geo、geo、geo、geo | 60.7 |
| stkb4_0201 | O1 | 010_potted_meat_can | 疊在別的物體上 |  | 失敗（6） | 失敗（6） | 成功（2） | geo、OK | 57.8 |
| stkb4_0201 | O2 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | OK | 26.0 |
| stkb4_0201 | O3 | 007_tuna_fish_can | 疊在別的物體上 | ★ | 成功（1） | 失敗（6） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 69.5 |
| stkb4_0202 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | 20.6 |
| stkb4_0202 | O1 | 002_master_chef_can | 疊在別的物體上 | ★ | 成功（1） | 成功（3） | 成功（1） | OK | 7.5 |
| stkb4_0202 | O2 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | OK | 35.4 |
| stkb4_0202 | O3 | 065-c_cups | 疊在別的物體上 |  | 失敗（6） | 失敗（6） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、done_position、symbolic | 69.5 |
| stkb4_0204 | O0 | 009_gelatin_box | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | OK | 69.1 |
| stkb4_0204 | O1 | 038_padlock | 疊在別的物體上 | ★ | 成功（1） | 成功（4） | 成功（1） | OK | 50.4 |
| stkb4_0204 | O2 | 005_tomato_soup_can | 被壓 |  | 成功（2） | 失敗（6） | 成功（1） | OK | 33.0 |
| stkb4_0204 | O3 | 065-a_cups | 疊在別的物體上 |  | 成功（1） | 成功（1） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、done_position | 69.3 |
| stkb5_0189 | O0 | 036_wood_block | 被壓 |  | 成功（2） | 成功（2） | 成功（1） | OK | 38.7 |
| stkb5_0189 | O1 | 005_tomato_soup_can | 疊在別的物體上 | ★ | 成功（1） | 成功（1） | 成功（1） | OK | 22.0 |
| stkb5_0189 | O2 | 009_gelatin_box | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | 138.7 |
| stkb5_0189 | O3 | 065-a_cups | 疊在別的物體上 |  | 成功（1） | 失敗（6） | 成功（1） | OK | 78.5 |
| stkb5_0189 | O4 | 057_racquetball | 單獨 |  | 成功（1） | 成功（1） | 成功（1） | OK | 82.3 |
| stkb5_0190 | O0 | 008_pudding_box | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | 22.3 |
| stkb5_0190 | O1 | 002_master_chef_can | 疊在別的物體上 | ★ | 成功（1） | 成功（1） | 成功（1） | OK | 8.5 |
| stkb5_0190 | O2 | 007_tuna_fish_can | 被壓 |  | 成功（2） | 成功（2） | 成功（2） | symbolic、OK | 36.4 |
| stkb5_0190 | O3 | 065-c_cups | 疊在別的物體上 |  | 失敗（6） | 失敗（6） | 成功（1） | OK | 19.2 |
| stkb5_0190 | O4 | 031_spoon | 單獨 |  | 失敗（6） | 失敗（6） | 失敗（6） | geo、not_hold_target、not_hold_target、not_hold_target、geo、not_hold_target | 66.1 |

## g13 開跑前檢查：第 2–6 輪溫度 1 取樣（2026-10-28；plan_llava_g13.py，尚未跑 32 題）
規格（使用者 2026-10-28）：基底 g12，唯一變因＝第 2–6 輪改取樣（Stechly et al. ICLR 2025 arXiv 2402.08115：「The LLM (at t = 1) is asked the same question over
and over until the verifier certifies it」；Blocksworld 標準 40% → 取樣 k=15 68%、k=25 72%；同表首錯回饋 87%）。參數 do_sample=True、temperature=1.0、top_p=1.0、top_k=0；
種子 (crc32("<scene>_O<t>_s<seed_base>") + 輪次) mod 2^32，每輪 generate 前 torch.manual_seed。第一輪 prompt 與 g12 diff 0 行。
檢查題 stkb4_0200 O3、seed_base 0（診斷 root：`llm_label_plan_g13_repro1`、`_repro2`、`_repro_notopk`，只含該題）：
- 可重現：同種子跑兩次，6 輪原文逐字相同。
- 輸出品質：5 個取樣輪中 4 輪 JSON 錯誤、1 輪格式錯誤（含不存在的動作 "srcies"、"arser error"）；r2 輸出 86 token 即結束（中途取樣到結束符號）、r3 推理離題。
- top_k：transformers 5.17 未指定時以 `_get_default_generation_params()` 補 top_k=50（configuration_utils.py:617；utils.py:1935–1937）。
  不寫 top_k（=50）重跑同題同種子：取樣輪 r3、r5、r6 原文與 top_k=0 不同，r2、r4 相同；5 個取樣輪全為 JSON 錯誤。
  → top_k=0 對輸出有影響，但不寫 top_k 時輸出同樣壞掉；壞掉非 top_k=0 造成。
- **待驗證假設**：8B 4-bit 模型在 t=1 下分布太平、常取樣到離題或結束符號（僅 1 題 5 輪）。Stechly 用 GPT-4。

## 更正（2026-10-28）：重新規劃輸入方式的文獻依據
先前「決定：重新規劃採每輪新開」一節寫「g5–g7、g9a、g10a 的『對話累加 LLM 原文』……無文獻依據」，**此說法錯誤**（當時未讀全文）。讀全文後：
- **累加對話**：Wake et al. 2023（arXiv 2304.03893）§II：六個 prompt 以六輪對話輸入，「we practically included as much of the historical record as the token limit of
  ChatGPT would allow」，使用者回饋以對話接續（§III-B）；Stechly et al. 2025（arXiv 2402.08115）§4：「we design prompts that include the entire history of previously
  proposed solutions and the feedback they received」，附錄 A.5.4 為多輪對話。
- **每輪重組**：LLM³（arXiv 2403.11552；程式 prompt_llm 每次 messages=[user]、trace 只放回饋句）。
- **不明確**：SayPlan（arXiv 2307.06135）附錄 A「during iterative replanning only the Feedback component gets updated」，但 §5.2「allowing the LLM to reflect on its
  previous output」、附錄 L 範例中第二次輸出前有前一份計畫。
已讀全文清單與溫度設定見下一節。

## 文獻對照（全文讀過，2026-10-28）
| 論文 | LLM | 溫度 | 重新規劃輸入 | 回饋/重試上限 | 讀到的範圍 |
|---|---|---|---|---|---|
| SayPlan（CoRL 2023） | GPT-4（語意搜尋另比 GPT-3.5） | 未寫 | 見上節（不明確） | 重新規劃最多 5 次；固定 prompt ≈3900 token；GPT-4 8192 token 上限 | 正文＋附錄 A、B、C 說明、G 說明、H、J–L；附錄 C 任務列表、D/E 場景圖、F/G 結果大表只瀏覽 |
| LLM³（IROS 2024） | GPT-4 Turbo（程式 gpt-4-0125-preview） | 論文未寫（程式 get_response 預設 0.0） | 每輪重組，trace 最多 k 筆 | #LM 上限 20；zero-shot；每設定 10 次 | 全文 |
| Text2Motion（2023） | text-davinci-003（shooting）、code-davinci-002（其餘） | 0（附錄 A.3「temperature setting of 0 for all LLM queries」） | 不做任務層重新規劃（§5.5） | — | 正文＋附錄 A–D |
| Wake et al. 2023 | gpt-3.5-turbo（Azure） | 多次試驗設最大（Table II）；回饋實驗設最小（Table III） | 累加對話 | 14 情境，回饋 0–3 輪內全部成功 | 全文含附錄 A–C |
| Stechly et al.（ICLR 2025） | GPT-4 | 回饋條件未寫；取樣條件 t=1 | 累加完整歷史 | 最多 15 輪；Blocksworld 100 題 | 正文＋附錄 A.1、A.2、A.5.1–A.5.4 |
| Valmeekam et al. 2023（自我批評） | GPT-4 | 0（「thereby making it deterministic」） | 未寫（引 [12] backprompting） | 最多 15 輪；VAL 回饋 88/100 | 全文 |
| PlanBench（NeurIPS 2023 D&B） | GPT-4（8k）、text-davinci-002 | 0（附錄 A.2） | 不適用（單次） | Blocksworld 生成 GPT-4 206/600 | 正文＋附錄 A.1–A.4 |
| Reflexion（NeurIPS 2023） | ALFWorld：GPT-3；程式：GPT-4 | HotPotQA 對照組 0.7；其餘未寫 | 反思文字存記憶（最多 3 筆），每次試驗重置環境 | ALFWorld 134 題 130 完成 | 正文＋附錄 A–B |
我們：llama3-llava-next-8b、bnb 4-bit、只輸入文字、greedy（g13 試 t=1）。以上 8 篇沒有一篇用 8B 等級開源模型。

## PlanBench Blocksworld 原設定只換模型：前 50 題（2026-10-28；commit ee3060e）
目的（使用者 2026-10-28）：同任務、同 prompt、同評分下，比較我們的模型與 GPT-4。g1–g13 皆未做過此對照。
- 資料：PlanBench 官方 repo karthikv792/LLMs-Planning（commit fc638a1）plan-bench/prompts/blocksworld/task_1_plan_generation.json（500 題 one-shot，原文不改）。
  repo 附 GPT-4（gpt-4_chat）對同 500 題的結果 157/500（31.4%）；論文 Table 1 為 206/600（34.3%），題數不同，以 repo 500 題為準。
- 呼叫：照 repo utils/llm_utils.py '_chat'：system「You are the planner assistant who comes up with correct plans.」＋ user＝query，溫度 0。
- 模型：llava-hf/llama3-llava-next-8b-hf，bnb 4-bit，只輸入文字，greedy，max_new_tokens 400，stop_strings [PLAN END]。prompt 513–712 token（中位 593）。
- 評分：repo 的 response_evaluation.py（text_to_plan＋VAL，planner_tools/VAL/validate），獨立 venv（tarski 0.7.0、pddl 0.2.0），使用者同意執行外部程式。
- 評分流程驗證：同流程評 GPT-4 在同 50 題的原始回應 → 21 正確（49 題有回應），與 repo 記錄 21 一致。
- 輸出：<repo>/plan-bench/responses|results/blocksworld/llava8b4bit/（另有 gpt4check 驗證用）。

| 模型 | 前 50 題（instance 2–51）正確 |
|---|---|
| GPT-4（repo 記錄） | 21 |
| LLaVA-NeXT 8B 4-bit（我們） | **0** |

- 50 題計畫皆擷取成功（擷取為空 0）；4 題達 max_new 400。
- 「照抄範例」不成立：第一步與範例第一步逐字相同 5/50、整份計畫與範例相同 0/50、用到本題沒有的積木 0/50。
- 例 instance 2：初始「red 在 blue 上」，第一步卻「unstack the blue block from on top of the red block」（方向讀反；僅此 1 例觀察，未統計）。
- 全 500 題：見下節。

### 全 500 題（engine llava8b4bit_full；同設定、同評分）
| 模型 | 500 題正確 |
|---|---|
| GPT-4（repo 記錄） | 157（31.4%） |
| LLaVA-NeXT 8B 4-bit（我們） | **8（1.6%）** |

依最短計畫步數（標準答案步數）：

| 最短步數 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|
| 題數 | 30 | 56 | 114 | 139 | 113 | 46 | 1 | 1 |
| 我們正確 | 0 | 6 | 1 | 1 | 0 | 0 | 0 | 0 |
| GPT-4 正確 | 11 | 23 | 39 | 33 | 39 | 12 | 0 | 0 |

- 擷取為空 0；43 題達 max_new 400。我們正確的 8 題中 4 題 GPT-4 也正確。
- 可重現：500 題版本前 50 題原文與 50 題版本逐字相同（50/50）。
- 積木數：4 塊 445 題、5 塊 55 題。GPT-4 正確率不隨步數明顯下降（2 步 11/30），「步數多所以難」不能解釋 GPT-4 的 31.4%。

## g12 換模型：Qwen2.5-14B-Instruct vs LLaVA-NeXT 8B（8 場 32 題，GT 場景圖；2026-10-29；commit 34914bd）
規格（使用者 2026-10-29「兩種都先跑少一點題目看結果」）：g12 原樣，只換模型。Qwen/Qwen2.5-14B-Instruct（Apache-2.0，rev cf98f3b3），bnb 4-bit，
chat template 用模型內建（無 system 時 template 自動補「You are Qwen, created by Alibaba Cloud. You are a helpful assistant.」，照用）；
呼叫參數 do_sample=False、repetition_penalty=1.0、max_new_tokens 800（覆蓋模型 generation_config 預設 1.05／sampling；
build_meta 的 generation_config_effective 欄位記的是模型檔預設值，非實際生效值）。8B 第一輪 prompt 修改前後 diff 0。
8B 不重跑，用 g12 既有結果。輸出 `data/eval/llm_label_plan_stkb{3,4,5}_g12qwen/`；8 檔、0 錯誤。分母 32；排除項：無。

| 模型 | 32 題成功 | 被壓 14 | 疊在別的物體上 14 | 單獨 4 | 第一輪可行 | 總生成次數 | 總耗時 s |
|---|---|---|---|---|---|---|---|
| LLaVA-NeXT 8B（g12） | 25 | 12 | 10 | 3 | 18 | 74 | 1338 |
| Qwen2.5-14B（g12qwen） | 25 | 12 | 11 | 2 | 20 | 79 | 1707 |

8B→Qwen 逐題：成→成 21、成→敗 4、敗→成 4、敗→敗 3。
- Qwen 79 輪中 33 輪 JSON 不可解析；其中 29 輪錯在 environment 欄位附近：environment_after 物件後多一個逗號（例「...["under(O1)"]}]},\\n}」）。
  Qwen 轉失敗 4 題中 3 題（stkb3_0020 O2、stkb4_0200 O1、stkb4_0204 O0）6 輪大多為 JSON 錯誤。
- Qwen 轉成功 4 題：stkb4_0200 O3、stkb4_0202 O3、stkb4_0204 O3（目標疊在 O2 上，8B 6 輪皆先拿 O2）、stkb4_0201 O0，前三題皆第 1 輪可行。
- PlanBench 對照（同日）：Qwen 前 50 題 1/50（bloom 切割後）、8B 0/50；GPT-4 21/50。

### 逐題（32 題）
| 場景 | 目標 | GT 名 | 類型 | 8B（生成次數） | Qwen（生成次數） | 8B 各輪 | Qwen 各輪 | 8B t_total s | Qwen t_total s |
|---|---|---|---|---|---|---|---|---|---|
| stkb3_0013 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | symbolic、OK | OK | 30.0 | 34.8 |
| stkb3_0013 | O1 | 007_tuna_fish_can | 疊在別的物體上 | 成功（1） | 成功（1） | OK | OK | 12.6 | 16.4 |
| stkb3_0013 | O2 | 021_bleach_cleanser | 單獨 | 成功（1） | 成功（1） | OK | OK | 6.8 | 11.0 |
| stkb3_0020 | O0 | 002_master_chef_can | 被壓 | 成功（2） | 成功（4） | symbolic、OK | JSON、JSON、JSON、OK | 21.8 | 54.4 |
| stkb3_0020 | O1 | 007_tuna_fish_can | 疊在別的物體上 | 成功（1） | 成功（1） | OK | OK | 12.6 | 17.7 |
| stkb3_0020 | O2 | 054_softball | 單獨 | 成功（1） | 失敗（6） | OK | JSON、JSON、JSON、JSON、JSON、JSON | 16.0 | 48.6 |
| stkb4_0200 | O0 | 008_pudding_box | 被壓 | 成功（1） | 成功（2） | OK | JSON、OK | 24.3 | 36.6 |
| stkb4_0200 | O1 | 036_wood_block | 疊在別的物體上 | 成功（1） | 失敗（6） | OK | JSON、JSON、JSON、symbolic、JSON、JSON | 8.7 | 63.7 |
| stkb4_0200 | O2 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | geo、geo、geo、geo、geo、geo | geo、geo、geo、not_hold_target、not_hold_target、geo | 54.1 | 88.4 |
| stkb4_0200 | O3 | 010_potted_meat_can | 疊在別的物體上 | 失敗（6） | 成功（1） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | OK | 69.4 | 23.7 |
| stkb4_0201 | O0 | 008_pudding_box | 被壓 | 失敗（6） | 成功（6） | geo、geo、geo、geo、geo、geo | JSON、geo、symbolic、symbolic、geo、OK | 60.7 | 159.3 |
| stkb4_0201 | O1 | 010_potted_meat_can | 疊在別的物體上 | 成功（2） | 成功（3） | geo、OK | JSON、geo、OK | 57.8 | 76.8 |
| stkb4_0201 | O2 | 036_wood_block | 被壓 | 成功（1） | 成功（1） | OK | OK | 26.0 | 25.7 |
| stkb4_0201 | O3 | 007_tuna_fish_can | 疊在別的物體上 | 失敗（6） | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | symbolic、JSON、JSON、JSON、JSON、JSON | 69.5 | 66.1 |
| stkb4_0202 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（2） | symbolic、OK | JSON、OK | 20.6 | 32.6 |
| stkb4_0202 | O1 | 002_master_chef_can | 疊在別的物體上 | 成功（1） | 成功（1） | OK | OK | 7.5 | 12.4 |
| stkb4_0202 | O2 | 036_wood_block | 被壓 | 成功（1） | 成功（1） | OK | OK | 35.4 | 35.2 |
| stkb4_0202 | O3 | 065-c_cups | 疊在別的物體上 | 失敗（6） | 成功（1） | symbolic、symbolic、symbolic、symbolic、done_position、symbolic | OK | 69.5 | 30.2 |
| stkb4_0204 | O0 | 009_gelatin_box | 被壓 | 成功（1） | 失敗（6） | OK | JSON、JSON、JSON、JSON、JSON、JSON | 69.1 | 66.2 |
| stkb4_0204 | O1 | 038_padlock | 疊在別的物體上 | 成功（1） | 成功（1） | OK | OK | 50.4 | 60.0 |
| stkb4_0204 | O2 | 005_tomato_soup_can | 被壓 | 成功（1） | 成功（1） | OK | OK | 33.0 | 41.4 |
| stkb4_0204 | O3 | 065-a_cups | 疊在別的物體上 | 失敗（6） | 成功（1） | symbolic、symbolic、symbolic、symbolic、symbolic、done_position | OK | 69.3 | 30.7 |
| stkb5_0189 | O0 | 036_wood_block | 被壓 | 成功（1） | 成功（1） | OK | OK | 38.7 | 49.5 |
| stkb5_0189 | O1 | 005_tomato_soup_can | 疊在別的物體上 | 成功（1） | 成功（1） | OK | OK | 22.0 | 28.3 |
| stkb5_0189 | O2 | 009_gelatin_box | 被壓 | 成功（2） | 成功（1） | symbolic、OK | OK | 138.7 | 149.9 |
| stkb5_0189 | O3 | 065-a_cups | 疊在別的物體上 | 成功（1） | 成功（1） | OK | OK | 78.5 | 90.1 |
| stkb5_0189 | O4 | 057_racquetball | 單獨 | 成功（1） | 成功（1） | OK | OK | 82.3 | 94.5 |
| stkb5_0190 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | symbolic、OK | OK | 22.3 | 24.6 |
| stkb5_0190 | O1 | 002_master_chef_can | 疊在別的物體上 | 成功（1） | 成功（1） | OK | OK | 8.5 | 13.8 |
| stkb5_0190 | O2 | 007_tuna_fish_can | 被壓 | 成功（2） | 成功（1） | symbolic、OK | OK | 36.4 | 38.5 |
| stkb5_0190 | O3 | 065-c_cups | 疊在別的物體上 | 成功（1） | 失敗（6） | OK | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 19.2 | 72.3 |
| stkb5_0190 | O4 | 031_spoon | 單獨 | 失敗（6） | 失敗（6） | geo、not_hold_target、not_hold_target、not_hold_target、geo、not_hold_target | geo、geo、JSON、JSON、JSON、JSON | 66.1 | 113.7 |

## 正式結果：Qwen2.5-14B-Instruct，240 題（GT 場景圖；2026-10-29；commit 2569f19）
定案（使用者 2026-10-29）：規劃層是語意圖的下游示範，用現成 LLM、不微調；本節為凍結版本的正式結果，之後不再為規劃成功率調整。
設定：plan_llava_g12（每輪新開＋LLM³ trace、HEADER 用語回饋、under、no_ik 等幾何回饋、pick 自動放下、放下可再拿＋工作空間球內離其他物體最遠的空位、
無 infeasible、environment 欄位）＋ --model Qwen/Qwen2.5-14B-Instruct（rev cf98f3b3，bnb 4-bit，內建 chat template）、--repetition-penalty 1.0、
greedy、max_new 800、--lenient-json（嚴格解析失敗時才去掉 } ] 前多餘逗號）。場景圖＝GT（llm_label_sg_perview）；grasp oracle 用 GT 網格。
選 Qwen 的依據：同 8 場 32 題 g12 下 8B 25/32、Qwen 25/32；Qwen 失敗中 3 題為 JSON 多逗號、拿掉後該輪計畫可行 → 寬鬆解析下 28/32。
輸出 `data/eval/llm_label_plan_stkb{3,4,5,6}_final_qwen/`；55 檔、0 錯誤。分母 240（每物體一題）；排除項：無。

| 組 | 場景 | 題數 | 第一輪可行 | 規劃成功 | 6 輪仍失敗 | 平均生成次數 | 耗時 s |
|---|---|---|---|---|---|---|---|
| stkb3 | 20 | 60 | 42 | 43 | 17 | 2.43 | 2240 |
| stkb4 | 10 | 40 | 24 | 31 | 9 | 2.45 | 1720 |
| stkb5 | 10 | 50 | 36 | 37 | 13 | 2.32 | 2985 |
| stkb6 | 15 | 90 | 59 | 73 | 17 | 2.14 | 4266 |
| **合計** | 55 | 240 | 161 | **184（76.7%）** | 56 | — | 11211（3.1 h） |

依目標類型：被壓 58/80、疊在別的物體上 68/80、單獨 58/80。
（**不可比**：g5（8B，2026-10-27）與 g12 設定差異多項——回饋用語、under、每輪新開＋trace、無 infeasible、自動放下、可再拿＋空位、environment 欄位、寬鬆解析——
 差距不能歸因模型；逐題表最後一欄的 g5 結果僅供參考。同設定的 8B 240 題見下一節。）

失敗 56 題歸因（依該題所有輪次中目標的 grasp 檢查）：
| 歸因 | 題數 |
|---|---|
| 目標不可夾：只有 too_wide | 35 |
| 目標不可夾：too_wide 以外另有 no_grasp_height_table / no_ik / failed | 9 |
| 目標的 pick 從未送到幾何檢查（規劃層失敗） | 12 |
| 目標曾可夾卻失敗 | 0 |

- 44/56 失敗題的目標在任何輪次皆幾何不可夾（夾爪開口 0.12 m 等限制），與規劃無關；規劃層本身造成的失敗為 12 題。
- 限制：PlanBench Blocksworld 原設定下（2026-10-28/29）GPT-4 157/500、8B 8/500、Qwen 前 50 題 1/50——LLM 自主規劃能力有限；本流程的成功依賴外部檢查與回饋迴圈。

### 逐題（240 題；各輪結果後 * 表示該輪用到寬鬆 JSON 解析）
| 組 | 場景 | 目標 | GT 名 | 類型 | 結果（生成次數） | 各輪 | t_total s | 失敗歸因 | g5（8B）結果 |
|---|---|---|---|---|---|---|---|---|---|
| stkb3 | 0001 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 25.3 | — | 成功（2） |
| stkb3 | 0001 | O1 | 004_sugar_box | 疊在別的物體上 | 成功（1） | OK | 14.5 | — | 成功（1） |
| stkb3 | 0001 | O2 | 065-a_cups | 單獨 | 成功（1） | OK* | 22.2 | — | 成功（1） |
| stkb3 | 0002 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 29.8 | — | 成功（2） |
| stkb3 | 0002 | O1 | 065-e_cups | 疊在別的物體上 | 成功（1） | OK | 19.9 | — | 成功（1） |
| stkb3 | 0002 | O2 | 077_rubiks_cube | 單獨 | 成功（1） | OK* | 16.5 | — | 成功（1） |
| stkb3 | 0003 | O0 | 002_master_chef_can | 被壓 | 成功（1） | OK | 61.6 | — | 成功（2） |
| stkb3 | 0003 | O1 | 038_padlock | 疊在別的物體上 | 成功（1） | OK | 56.7 | — | 成功（1） |
| stkb3 | 0003 | O2 | 019_pitcher_base | 單獨 | 失敗（6） | geo*、geo*、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 50.9 | 目標不可夾：too_wide×2 | 無法完成（4） |
| stkb3 | 0004 | O0 | 002_master_chef_can | 被壓 | 成功（1） | OK | 34.1 | — | 成功（2） |
| stkb3 | 0004 | O1 | 065-c_cups | 疊在別的物體上 | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 51.6 | 目標 pick 未送幾何檢查 | 成功（1） |
| stkb3 | 0004 | O2 | 042_adjustable_wrench | 單獨 | 失敗（6） | geo*、geo*、JSON、not_hold_target、not_hold_target、not_hold_target | 73.2 | 目標不可夾：no_grasp_height_table×7、too_wide×1 | 無法完成（4） |
| stkb3 | 0005 | O0 | 007_tuna_fish_can | 被壓 | 成功（1） | OK | 32.6 | — | 成功（1） |
| stkb3 | 0005 | O1 | 065-a_cups | 疊在別的物體上 | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 51.7 | 目標 pick 未送幾何檢查 | 成功（1） |
| stkb3 | 0005 | O2 | 038_padlock | 單獨 | 成功（1） | OK* | 115.1 | — | 成功（1） |
| stkb3 | 0006 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、symbolic、geo、geo、geo、geo | 79.0 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb3 | 0006 | O1 | 009_gelatin_box | 疊在別的物體上 | 成功（1） | OK | 17.3 | — | 成功（1） |
| stkb3 | 0006 | O2 | 030_fork | 單獨 | 失敗（6） | geo*、geo*、geo*、geo*、geo*、geo | 73.4 | 目標不可夾：no_grasp_height_table×7、too_wide×1 | 無法完成（4） |
| stkb3 | 0007 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、symbolic、geo、geo、geo、not_hold_target | 75.5 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb3 | 0007 | O1 | 065-g_cups | 疊在別的物體上 | 成功（1） | OK | 19.0 | — | 成功（1） |
| stkb3 | 0007 | O2 | 006_mustard_bottle | 單獨 | 成功（1） | OK* | 10.6 | — | 成功（1） |
| stkb3 | 0008 | O0 | 036_wood_block | 被壓 | 成功（1） | OK | 64.6 | — | 成功（1） |
| stkb3 | 0008 | O1 | 065-a_cups | 疊在別的物體上 | 成功（1） | OK | 53.6 | — | 成功（1） |
| stkb3 | 0008 | O2 | 015_peach | 單獨 | 成功（1） | OK* | 55.5 | — | 成功（1） |
| stkb3 | 0009 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 28.1 | — | 成功（2） |
| stkb3 | 0009 | O1 | 061_foam_brick | 疊在別的物體上 | 成功（1） | OK | 18.8 | — | 成功（1） |
| stkb3 | 0009 | O2 | 053_mini_soccer_ball | 單獨 | 失敗（6） | geo*、not_hold_target、not_hold_target、geo*、not_hold_target、not_hold_target | 55.5 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb3 | 0010 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、geo、not_hold_target、not_hold_target、not_hold_target | 66.9 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb3 | 0010 | O1 | 025_mug | 疊在別的物體上 | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 50.9 | 目標 pick 未送幾何檢查 | 成功（1） |
| stkb3 | 0010 | O2 | 011_banana | 單獨 | 成功（1） | OK* | 25.1 | — | 成功（1） |
| stkb3 | 0011 | O0 | 026_sponge | 被壓 | 成功（1） | OK | 28.1 | — | 成功（2） |
| stkb3 | 0011 | O1 | 004_sugar_box | 疊在別的物體上 | 成功（1） | OK | 9.7 | — | 成功（1） |
| stkb3 | 0011 | O2 | 065-c_cups | 單獨 | 成功（1） | OK* | 18.8 | — | 成功（1） |
| stkb3 | 0012 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 22.5 | — | 成功（2） |
| stkb3 | 0012 | O1 | 065-h_cups | 疊在別的物體上 | 成功（1） | OK | 13.9 | — | 成功（1） |
| stkb3 | 0012 | O2 | 065-f_cups | 單獨 | 成功（2） | symbolic*、OK* | 38.3 | — | 成功（1） |
| stkb3 | 0013 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 30.8 | — | 成功（2） |
| stkb3 | 0013 | O1 | 007_tuna_fish_can | 疊在別的物體上 | 成功（1） | OK | 15.6 | — | 失敗（6） |
| stkb3 | 0013 | O2 | 021_bleach_cleanser | 單獨 | 成功（1） | OK | 10.6 | — | 成功（1） |
| stkb3 | 0014 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、JSON、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 81.0 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb3 | 0014 | O1 | 065-j_cups | 疊在別的物體上 | 成功（1） | OK | 17.0 | — | 成功（1） |
| stkb3 | 0014 | O2 | 052_extra_large_clamp | 單獨 | 失敗（6） | geo*、geo*、geo*、not_hold_target、not_hold_target、not_hold_target | 53.1 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb3 | 0015 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 18.8 | — | 成功（2） |
| stkb3 | 0015 | O1 | 002_master_chef_can | 疊在別的物體上 | 成功（1） | OK | 10.1 | — | 成功（1） |
| stkb3 | 0015 | O2 | 003_cracker_box | 單獨 | 失敗（6） | geo*、geo*、geo*、geo*、geo*、geo* | 79.5 | 目標不可夾：failed×6、no_ik×1、too_wide×1 | 無法完成（4） |
| stkb3 | 0016 | O0 | 009_gelatin_box | 被壓 | 成功（1） | OK | 33.1 | — | 成功（2） |
| stkb3 | 0016 | O1 | 065-e_cups | 疊在別的物體上 | 成功（1） | OK | 20.4 | — | 成功（1） |
| stkb3 | 0016 | O2 | 065-h_cups | 單獨 | 成功（1） | OK* | 17.1 | — | 成功（1） |
| stkb3 | 0017 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、symbolic、geo、geo、geo、geo | 72.6 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb3 | 0017 | O1 | 065-h_cups | 疊在別的物體上 | 成功（1） | OK | 17.0 | — | 成功（1） |
| stkb3 | 0017 | O2 | 025_mug | 單獨 | 成功（1） | OK* | 13.9 | — | 成功（1） |
| stkb3 | 0018 | O0 | 005_tomato_soup_can | 被壓 | 成功（1） | OK | 26.3 | — | 成功（2） |
| stkb3 | 0018 | O1 | 065-a_cups | 疊在別的物體上 | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 51.1 | 目標 pick 未送幾何檢查 | 成功（1） |
| stkb3 | 0018 | O2 | 036_wood_block | 單獨 | 成功（1） | OK* | 10.4 | — | 成功（1） |
| stkb3 | 0019 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 66.1 | 目標不可夾：too_wide×2 | 無法完成（4） |
| stkb3 | 0019 | O1 | 025_mug | 疊在別的物體上 | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 51.7 | 目標 pick 未送幾何檢查 | 成功（1） |
| stkb3 | 0019 | O2 | 008_pudding_box | 單獨 | 成功（1） | OK* | 14.1 | — | 成功（1） |
| stkb3 | 0020 | O0 | 002_master_chef_can | 被壓 | 成功（1） | OK* | 22.5 | — | 成功（2） |
| stkb3 | 0020 | O1 | 007_tuna_fish_can | 疊在別的物體上 | 成功（1） | OK | 16.0 | — | 失敗（6） |
| stkb3 | 0020 | O2 | 054_softball | 單獨 | 成功（1） | OK* | 10.7 | — | 成功（1） |
| stkb4 | 0001 | O0 | 003_cracker_box | 被壓 | 成功（1） | OK | 29.5 | — | 成功（2） |
| stkb4 | 0001 | O1 | 065-b_cups | 疊在別的物體上 | 成功（1） | OK | 22.7 | — | 成功（1） |
| stkb4 | 0001 | O2 | 051_large_clamp | 單獨 | 失敗（6） | geo、geo、not_hold_target、geo、not_hold_target、not_hold_target | 64.5 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb4 | 0001 | O3 | 021_bleach_cleanser | 單獨 | 成功（1） | OK* | 11.7 | — | 成功（1） |
| stkb4 | 0002 | O0 | 009_gelatin_box | 被壓 | 成功（1） | OK | 45.8 | — | 成功（2） |
| stkb4 | 0002 | O1 | 065-b_cups | 疊在別的物體上 | 成功（1） | OK | 28.4 | — | 成功（1） |
| stkb4 | 0002 | O2 | 016_pear | 單獨 | 成功（1） | OK | 27.0 | — | 成功（1） |
| stkb4 | 0002 | O3 | 019_pitcher_base | 單獨 | 失敗（6） | geo*、geo*、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 60.0 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb4 | 0003 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 30.8 | — | 成功（2） |
| stkb4 | 0003 | O1 | 065-b_cups | 疊在別的物體上 | 成功（3） | JSON、symbolic、OK | 40.8 | — | 成功（1） |
| stkb4 | 0003 | O2 | 029_plate | 單獨 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 61.9 | 目標不可夾：too_wide×2 | 無法完成（4） |
| stkb4 | 0003 | O3 | 024_bowl | 單獨 | 失敗（6） | geo*、geo*、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 64.3 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb4 | 0004 | O0 | 009_gelatin_box | 被壓 | 成功（1） | OK | 35.2 | — | 成功（1） |
| stkb4 | 0004 | O1 | 077_rubiks_cube | 疊在別的物體上 | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 58.5 | 目標 pick 未送幾何檢查 | 成功（1） |
| stkb4 | 0004 | O2 | 043_phillips_screwdriver | 單獨 | 成功（1） | OK | 23.0 | — | 成功（1） |
| stkb4 | 0004 | O3 | 033_spatula | 單獨 | 成功（1） | OK* | 18.1 | — | 成功（1） |
| stkb4 | 0005 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 27.8 | — | 成功（2） |
| stkb4 | 0005 | O1 | 061_foam_brick | 疊在別的物體上 | 成功（1） | OK | 17.7 | — | 成功（1） |
| stkb4 | 0005 | O2 | 065-i_cups | 單獨 | 成功（1） | OK | 18.5 | — | 成功（1） |
| stkb4 | 0005 | O3 | 040_large_marker | 單獨 | 失敗（6） | geo*、geo*、geo*、geo*、geo*、geo* | 112.2 | 目標不可夾：no_grasp_height_table×14、too_wide×2 | 無法完成（4） |
| stkb4 | 0200 | O0 | 008_pudding_box | 被壓 | 成功（2） | JSON、OK | 32.5 | — | 成功（1） |
| stkb4 | 0200 | O1 | 036_wood_block | 疊在別的物體上 | 成功（2） | JSON、OK* | 22.1 | — | 失敗（6） |
| stkb4 | 0200 | O2 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、geo、not_hold_target、not_hold_target、geo | 83.4 | 目標不可夾：too_wide×2 | 無法完成（4） |
| stkb4 | 0200 | O3 | 010_potted_meat_can | 疊在別的物體上 | 成功（1） | OK | 22.5 | — | 失敗（6） |
| stkb4 | 0201 | O0 | 008_pudding_box | 被壓 | 成功（6） | JSON、geo、symbolic、symbolic、geo、OK | 147.1 | — | 成功（3） |
| stkb4 | 0201 | O1 | 010_potted_meat_can | 疊在別的物體上 | 成功（3） | JSON、geo、OK | 71.9 | — | 成功（4） |
| stkb4 | 0201 | O2 | 036_wood_block | 被壓 | 成功（1） | OK | 24.2 | — | 成功（2） |
| stkb4 | 0201 | O3 | 007_tuna_fish_can | 疊在別的物體上 | 失敗（6） | symbolic、symbolic*、symbolic*、symbolic*、symbolic*、symbolic* | 62.1 | 目標 pick 未送幾何檢查 | 失敗（6） |
| stkb4 | 0202 | O0 | 008_pudding_box | 被壓 | 成功（2） | JSON、OK | 30.7 | — | 成功（2） |
| stkb4 | 0202 | O1 | 002_master_chef_can | 疊在別的物體上 | 成功（1） | OK | 11.8 | — | 失敗（6） |
| stkb4 | 0202 | O2 | 036_wood_block | 被壓 | 成功（1） | OK | 32.9 | — | 成功（2） |
| stkb4 | 0202 | O3 | 065-c_cups | 疊在別的物體上 | 成功（1） | OK | 28.3 | — | 成功（1） |
| stkb4 | 0203 | O0 | 008_pudding_box | 被壓 | 成功（2） | JSON、OK | 38.4 | — | 成功（2） |
| stkb4 | 0203 | O1 | 065-f_cups | 疊在別的物體上 | 成功（1） | OK | 18.8 | — | 成功（1） |
| stkb4 | 0203 | O2 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、geo、geo、geo、geo | 84.2 | 目標不可夾：too_wide×2 | 無法完成（4） |
| stkb4 | 0203 | O3 | 065-g_cups | 疊在別的物體上 | 成功（1） | OK* | 21.5 | — | 成功（1） |
| stkb4 | 0204 | O0 | 009_gelatin_box | 被壓 | 成功（1） | OK* | 67.5 | — | 成功（2） |
| stkb4 | 0204 | O1 | 038_padlock | 疊在別的物體上 | 成功（1） | OK | 54.5 | — | 失敗（6） |
| stkb4 | 0204 | O2 | 005_tomato_soup_can | 被壓 | 成功（1） | OK | 38.8 | — | 成功（2） |
| stkb4 | 0204 | O3 | 065-a_cups | 疊在別的物體上 | 成功（1） | OK | 28.7 | — | 無法完成（4） |
| stkb5 | 0001 | O0 | 026_sponge | 被壓 | 成功（1） | OK | 75.9 | — | 成功（2） |
| stkb5 | 0001 | O1 | 038_padlock | 疊在別的物體上 | 成功（1） | OK | 51.9 | — | 成功（1） |
| stkb5 | 0001 | O2 | 065-c_cups | 單獨 | 成功（1） | OK | 31.1 | — | 成功（1） |
| stkb5 | 0001 | O3 | 032_knife | 單獨 | 失敗（6） | geo、geo、geo、geo、geo、geo | 102.2 | 目標不可夾：failed×1、no_grasp_height_table×5、no_ik×1、too_wide×1 | 無法完成（4） |
| stkb5 | 0001 | O4 | 053_mini_soccer_ball | 單獨 | 失敗（6） | geo、geo*、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 64.3 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb5 | 0002 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 153.8 | 目標不可夾：too_wide×2 | 無法完成（4） |
| stkb5 | 0002 | O1 | 050_medium_clamp | 疊在別的物體上 | 成功（1） | OK | 88.5 | — | 成功（1） |
| stkb5 | 0002 | O2 | 006_mustard_bottle | 單獨 | 成功（1） | OK | 12.5 | — | 成功（1） |
| stkb5 | 0002 | O3 | 029_plate | 單獨 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 67.6 | 目標不可夾：too_wide×2 | 無法完成（4） |
| stkb5 | 0002 | O4 | 025_mug | 單獨 | 成功（1） | OK | 18.0 | — | 成功（1） |
| stkb5 | 0003 | O0 | 002_master_chef_can | 被壓 | 成功（1） | OK | 82.5 | — | 成功（2） |
| stkb5 | 0003 | O1 | 077_rubiks_cube | 疊在別的物體上 | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 63.0 | 目標 pick 未送幾何檢查 | 成功（1） |
| stkb5 | 0003 | O2 | 055_baseball | 單獨 | 成功（1） | OK | 40.1 | — | 成功（1） |
| stkb5 | 0003 | O3 | 040_large_marker | 單獨 | 失敗（6） | geo、geo、geo、geo、geo、geo | 219.2 | 目標不可夾：no_grasp_height_table×14、too_wide×2 | 失敗（6） |
| stkb5 | 0003 | O4 | 014_lemon | 單獨 | 成功（1） | OK | 54.4 | — | 成功（1） |
| stkb5 | 0004 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | JSON、geo、geo、geo、geo、not_hold_target | 97.0 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb5 | 0004 | O1 | 026_sponge | 疊在別的物體上 | 成功（1） | OK | 31.4 | — | 成功（1） |
| stkb5 | 0004 | O2 | 061_foam_brick | 單獨 | 成功（1） | OK | 26.1 | — | 成功（1） |
| stkb5 | 0004 | O3 | 007_tuna_fish_can | 單獨 | 成功（1） | OK | 19.8 | — | 成功（1） |
| stkb5 | 0004 | O4 | 065-j_cups | 單獨 | 成功（1） | OK | 20.0 | — | 成功（1） |
| stkb5 | 0005 | O0 | 002_master_chef_can | 被壓 | 成功（1） | OK | 71.0 | — | 成功（2） |
| stkb5 | 0005 | O1 | 065-c_cups | 疊在別的物體上 | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 62.4 | 目標 pick 未送幾何檢查 | 成功（1） |
| stkb5 | 0005 | O2 | 013_apple | 單獨 | 成功（1） | OK | 65.1 | — | 成功（1） |
| stkb5 | 0005 | O3 | 017_orange | 單獨 | 成功（1） | OK | 68.8 | — | 成功（1） |
| stkb5 | 0005 | O4 | 038_padlock | 單獨 | 成功（1） | OK | 97.9 | — | 成功（1） |
| stkb5 | 0189 | O0 | 036_wood_block | 被壓 | 成功（1） | OK | 44.6 | — | 成功（2） |
| stkb5 | 0189 | O1 | 005_tomato_soup_can | 疊在別的物體上 | 成功（1） | OK | 26.8 | — | 失敗（6） |
| stkb5 | 0189 | O2 | 009_gelatin_box | 被壓 | 成功（1） | OK | 140.1 | — | 成功（2） |
| stkb5 | 0189 | O3 | 065-a_cups | 疊在別的物體上 | 成功（1） | OK | 84.3 | — | 成功（1） |
| stkb5 | 0189 | O4 | 057_racquetball | 單獨 | 成功（1） | OK | 89.0 | — | 成功（1） |
| stkb5 | 0190 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 22.7 | — | 成功（2） |
| stkb5 | 0190 | O1 | 002_master_chef_can | 疊在別的物體上 | 成功（1） | OK | 13.0 | — | 失敗（6） |
| stkb5 | 0190 | O2 | 007_tuna_fish_can | 被壓 | 成功（1） | OK | 36.1 | — | 成功（2） |
| stkb5 | 0190 | O3 | 065-c_cups | 疊在別的物體上 | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 68.0 | 目標 pick 未送幾何檢查 | 成功（1） |
| stkb5 | 0190 | O4 | 031_spoon | 單獨 | 失敗（6） | geo、geo、geo*、geo、geo*、geo* | 114.2 | 目標不可夾：failed×1、no_grasp_height_table×4、no_ik×2、too_wide×1 | 無法完成（4） |
| stkb5 | 0191 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、geo、not_hold_target、not_hold_target、not_hold_target | 99.4 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb5 | 0191 | O1 | 065-c_cups | 疊在別的物體上 | 成功（1） | OK | 24.8 | — | 成功（1） |
| stkb5 | 0191 | O2 | 036_wood_block | 被壓 | 成功（1） | OK | 29.8 | — | 成功（2） |
| stkb5 | 0191 | O3 | 065-d_cups | 疊在別的物體上 | 成功（1） | OK | 26.8 | — | 成功（1） |
| stkb5 | 0191 | O4 | 003_cracker_box | 單獨 | 成功（1） | OK | 13.3 | — | 成功（1） |
| stkb5 | 0192 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 134.8 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb5 | 0192 | O1 | 050_medium_clamp | 疊在別的物體上 | 成功（1） | OK | 56.6 | — | 成功（1） |
| stkb5 | 0192 | O2 | 002_master_chef_can | 被壓 | 成功（1） | OK | 32.5 | — | 成功（2） |
| stkb5 | 0192 | O3 | 065-f_cups | 疊在別的物體上 | 成功（2） | symbolic、OK | 37.5 | — | 成功（1） |
| stkb5 | 0192 | O4 | 016_pear | 單獨 | 成功（1） | OK* | 31.3 | — | 成功（1） |
| stkb5 | 0193 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 97.0 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb5 | 0193 | O1 | 065-d_cups | 疊在別的物體上 | 成功（1） | OK | 21.4 | — | 成功（1） |
| stkb5 | 0193 | O2 | 002_master_chef_can | 被壓 | 成功（1） | OK | 20.0 | — | 成功（2） |
| stkb5 | 0193 | O3 | 005_tomato_soup_can | 疊在別的物體上 | 成功（1） | OK | 15.6 | — | 成功（1） |
| stkb5 | 0193 | O4 | 065-j_cups | 單獨 | 成功（1） | OK | 20.7 | — | 成功（1） |
| stkb6 | 0001 | O0 | 077_rubiks_cube | 被壓 | 成功（1） | OK | 39.3 | — | 成功（2） |
| stkb6 | 0001 | O1 | 065-a_cups | 疊在別的物體上 | 成功（1） | OK | 25.5 | — | 成功（1） |
| stkb6 | 0001 | O2 | 030_fork | 單獨 | 失敗（6） | JSON、geo、geo、geo、not_hold_target、not_hold_target | 77.7 | 目標不可夾：no_grasp_height_table×7、too_wide×1 | 無法完成（4） |
| stkb6 | 0001 | O3 | 024_bowl | 單獨 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 73.3 | 目標不可夾：too_wide×2 | 無法完成（4） |
| stkb6 | 0001 | O4 | 065-b_cups | 單獨 | 成功（2） | not_hold_target、OK | 52.1 | — | 成功（1） |
| stkb6 | 0001 | O5 | 006_mustard_bottle | 單獨 | 成功（1） | OK | 13.6 | — | 成功（1） |
| stkb6 | 0002 | O0 | 003_cracker_box | 被壓 | 成功（1） | OK | 58.5 | — | 成功（2） |
| stkb6 | 0002 | O1 | 065-b_cups | 疊在別的物體上 | 成功（3） | JSON、symbolic、OK | 69.9 | — | 成功（1） |
| stkb6 | 0002 | O2 | 065-f_cups | 單獨 | 成功（2） | JSON、OK | 94.5 | — | 成功（1） |
| stkb6 | 0002 | O3 | 077_rubiks_cube | 單獨 | 成功（1） | OK | 45.6 | — | 成功（1） |
| stkb6 | 0002 | O4 | 016_pear | 單獨 | 成功（2） | JSON、OK | 56.8 | — | 成功（1） |
| stkb6 | 0002 | O5 | 025_mug | 單獨 | 成功（1） | OK | 28.0 | — | 成功（1） |
| stkb6 | 0003 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 99.2 | 目標不可夾：too_wide×2 | 無法完成（4） |
| stkb6 | 0003 | O1 | 007_tuna_fish_can | 疊在別的物體上 | 成功（1） | OK | 20.6 | — | 成功（1） |
| stkb6 | 0003 | O2 | 036_wood_block | 單獨 | 成功（2） | JSON、OK | 26.1 | — | 成功（1） |
| stkb6 | 0003 | O3 | 026_sponge | 單獨 | 成功（2） | JSON、OK | 46.4 | — | 成功（1） |
| stkb6 | 0003 | O4 | 014_lemon | 單獨 | 成功（1） | OK | 30.9 | — | 成功（1） |
| stkb6 | 0003 | O5 | 005_tomato_soup_can | 單獨 | 成功（1） | OK* | 15.4 | — | 成功（1） |
| stkb6 | 0004 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 38.0 | — | 成功（2） |
| stkb6 | 0004 | O1 | 009_gelatin_box | 疊在別的物體上 | 成功（1） | OK | 25.2 | — | 成功（1） |
| stkb6 | 0004 | O2 | 004_sugar_box | 單獨 | 成功（2） | JSON、OK | 31.4 | — | 成功（1） |
| stkb6 | 0004 | O3 | 056_tennis_ball | 單獨 | 成功（1） | OK | 23.1 | — | 成功（1） |
| stkb6 | 0004 | O4 | 050_medium_clamp | 單獨 | 成功（1） | OK | 101.8 | — | 成功（1） |
| stkb6 | 0004 | O5 | 019_pitcher_base | 單獨 | 失敗（6） | geo、geo*、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 69.6 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb6 | 0005 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 47.4 | — | 成功（2） |
| stkb6 | 0005 | O1 | 065-g_cups | 疊在別的物體上 | 成功（3） | JSON、symbolic、OK | 50.7 | — | 成功（1） |
| stkb6 | 0005 | O2 | 054_softball | 單獨 | 成功（2） | JSON、OK | 31.4 | — | 成功（1） |
| stkb6 | 0005 | O3 | 044_flat_screwdriver | 單獨 | 成功（1） | OK | 52.3 | — | 成功（1） |
| stkb6 | 0005 | O4 | 018_plum | 單獨 | 成功（1） | OK | 31.5 | — | 成功（1） |
| stkb6 | 0005 | O5 | 052_extra_large_clamp | 單獨 | 失敗（6） | geo、geo*、geo*、not_hold_target、not_hold_target、not_hold_target | 80.0 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb6 | 0175 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 36.0 | — | 成功（2） |
| stkb6 | 0175 | O1 | 065-c_cups | 疊在別的物體上 | 成功（1） | OK | 26.0 | — | 成功（1） |
| stkb6 | 0175 | O2 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、geo、symbolic、geo、geo | 102.8 | 目標不可夾：too_wide×2 | 無法完成（4） |
| stkb6 | 0175 | O3 | 065-a_cups | 疊在別的物體上 | 成功（1） | OK | 29.3 | — | 成功（1） |
| stkb6 | 0175 | O4 | 012_strawberry | 單獨 | 成功（1） | OK | 30.6 | — | 成功（1） |
| stkb6 | 0175 | O5 | 031_spoon | 單獨 | 失敗（6） | geo*、geo*、geo*、JSON、JSON、JSON | 110.0 | 目標不可夾：no_grasp_height_table×3、no_ik×4、too_wide×1 | 無法完成（4） |
| stkb6 | 0176 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、geo、not_hold_target、not_hold_target、not_hold_target | 97.4 | 目標不可夾：too_wide×2 | 無法完成（3） |
| stkb6 | 0176 | O1 | 065-i_cups | 疊在別的物體上 | 失敗（6） | symbolic、symbolic、symbolic、symbolic、symbolic、symbolic | 76.1 | 目標 pick 未送幾何檢查 | 成功（1） |
| stkb6 | 0176 | O2 | 009_gelatin_box | 被壓 | 成功（1） | OK | 39.7 | — | 成功（2） |
| stkb6 | 0176 | O3 | 061_foam_brick | 疊在別的物體上 | 成功（1） | OK | 27.0 | — | 失敗（6） |
| stkb6 | 0176 | O4 | 053_mini_soccer_ball | 單獨 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、not_hold_target、geo | 82.1 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb6 | 0176 | O5 | 025_mug | 單獨 | 成功（1） | OK* | 19.1 | — | 成功（1） |
| stkb6 | 0177 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、geo、not_hold_target | 95.3 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb6 | 0177 | O1 | 008_pudding_box | 疊在別的物體上 | 成功（1） | OK | 19.7 | — | 成功（1） |
| stkb6 | 0177 | O2 | 002_master_chef_can | 被壓 | 成功（1） | OK | 33.6 | — | 成功（2） |
| stkb6 | 0177 | O3 | 007_tuna_fish_can | 疊在別的物體上 | 成功（1） | OK | 23.6 | — | 失敗（6） |
| stkb6 | 0177 | O4 | 056_tennis_ball | 單獨 | 成功（1） | OK | 23.6 | — | 成功（1） |
| stkb6 | 0177 | O5 | 065-b_cups | 單獨 | 成功（1） | OK | 29.2 | — | 成功（1） |
| stkb6 | 0178 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、geo、not_hold_target、not_hold_target、not_hold_target | 99.4 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb6 | 0178 | O1 | 065-d_cups | 疊在別的物體上 | 成功（1） | OK | 25.7 | — | 成功（1） |
| stkb6 | 0178 | O2 | 008_pudding_box | 被壓 | 成功（1） | OK | 41.8 | — | 成功（2） |
| stkb6 | 0178 | O3 | 065-b_cups | 疊在別的物體上 | 成功（1） | OK | 46.2 | — | 成功（1） |
| stkb6 | 0178 | O4 | 014_lemon | 單獨 | 成功（1） | OK | 30.9 | — | 成功（1） |
| stkb6 | 0178 | O5 | 065-a_cups | 單獨 | 成功（1） | OK* | 29.5 | — | 成功（1） |
| stkb6 | 0179 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、geo、not_hold_target | 101.7 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb6 | 0179 | O1 | 002_master_chef_can | 疊在別的物體上 | 成功（1） | OK | 20.8 | — | 成功（1） |
| stkb6 | 0179 | O2 | 026_sponge | 被壓 | 成功（1） | OK | 44.4 | — | 成功（2） |
| stkb6 | 0179 | O3 | 061_foam_brick | 疊在別的物體上 | 成功（1） | OK | 25.3 | — | 成功（1） |
| stkb6 | 0179 | O4 | 038_padlock | 單獨 | 成功（1） | OK | 128.2 | — | 成功（1） |
| stkb6 | 0179 | O5 | 065-i_cups | 單獨 | 成功（1） | OK* | 31.8 | — | 成功（1） |
| stkb6 | 0363 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK* | 25.5 | — | 成功（2） |
| stkb6 | 0363 | O1 | 036_wood_block | 疊在別的物體上 | 成功（3） | JSON、symbolic*、OK* | 41.1 | — | 成功（1） |
| stkb6 | 0363 | O2 | 026_sponge | 被壓 | 成功（1） | OK* | 35.3 | — | 成功（2） |
| stkb6 | 0363 | O3 | 004_sugar_box | 疊在別的物體上 | 成功（1） | OK* | 17.3 | — | 成功（1） |
| stkb6 | 0363 | O4 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo、not_hold_target、not_hold_target、not_hold_target、not_hold_target | 93.7 | 目標不可夾：too_wide×2 | 無法完成（4） |
| stkb6 | 0363 | O5 | 025_mug | 疊在別的物體上 | 失敗（6） | symbolic、symbolic*、symbolic*、symbolic*、symbolic*、symbolic* | 79.0 | 目標 pick 未送幾何檢查 | 無法完成（4） |
| stkb6 | 0364 | O0 | 008_pudding_box | 被壓 | 成功（1） | OK | 35.3 | — | 成功（1） |
| stkb6 | 0364 | O1 | 065-e_cups | 疊在別的物體上 | 成功（1） | OK* | 25.7 | — | 成功（1） |
| stkb6 | 0364 | O2 | 009_gelatin_box | 被壓 | 成功（1） | OK | 42.9 | — | 成功（2） |
| stkb6 | 0364 | O3 | 061_foam_brick | 疊在別的物體上 | 成功（2） | JSON、OK | 57.9 | — | 失敗（6） |
| stkb6 | 0364 | O4 | 007_tuna_fish_can | 被壓 | 成功（1） | OK | 37.7 | — | 成功（2） |
| stkb6 | 0364 | O5 | 065-c_cups | 疊在別的物體上 | 成功（1） | OK | 25.6 | — | 成功（1） |
| stkb6 | 0365 | O0 | 008_pudding_box | 被壓 | 成功（2） | JSON、OK* | 65.9 | — | 成功（1） |
| stkb6 | 0365 | O1 | 065-c_cups | 疊在別的物體上 | 成功（1） | OK* | 40.0 | — | 成功（1） |
| stkb6 | 0365 | O2 | 003_cracker_box | 被壓 | 成功（1） | OK | 30.8 | — | 成功（2） |
| stkb6 | 0365 | O3 | 065-b_cups | 疊在別的物體上 | 成功（2） | symbolic*、OK* | 40.4 | — | 成功（1） |
| stkb6 | 0365 | O4 | 009_gelatin_box | 被壓 | 成功（1） | OK | 39.6 | — | 成功（2） |
| stkb6 | 0365 | O5 | 077_rubiks_cube | 疊在別的物體上 | 成功（1） | OK | 26.9 | — | 成功（3） |
| stkb6 | 0366 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、symbolic、geo*、geo*、geo*、not_hold_target* | 100.6 | 目標不可夾：too_wide×2 | 失敗（6） |
| stkb6 | 0366 | O1 | 036_wood_block | 疊在別的物體上 | 成功（3） | JSON、symbolic*、OK* | 40.5 | — | 失敗（6） |
| stkb6 | 0366 | O2 | 009_gelatin_box | 被壓 | 成功（1） | OK* | 40.2 | — | 成功（2） |
| stkb6 | 0366 | O3 | 065-e_cups | 疊在別的物體上 | 成功（1） | OK* | 29.6 | — | 成功（1） |
| stkb6 | 0366 | O4 | 002_master_chef_can | 被壓 | 成功（1） | OK | 41.3 | — | 成功（2） |
| stkb6 | 0366 | O5 | 065-b_cups | 疊在別的物體上 | 成功（1） | OK | 36.5 | — | 成功（1） |
| stkb6 | 0367 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | geo、geo*、not_hold_target*、JSON、JSON、JSON | 101.5 | 目標不可夾：too_wide×2 | 無法完成（3） |
| stkb6 | 0367 | O1 | 004_sugar_box | 疊在別的物體上 | 成功（1） | OK | 19.6 | — | 成功（1） |
| stkb6 | 0367 | O2 | 036_wood_block | 被壓 | 成功（1） | OK | 31.0 | — | 成功（2） |
| stkb6 | 0367 | O3 | 065-c_cups | 疊在別的物體上 | 成功（1） | OK | 27.3 | — | 成功（1） |
| stkb6 | 0367 | O4 | 008_pudding_box | 被壓 | 成功（1） | OK | 31.2 | — | 成功（2） |
| stkb6 | 0367 | O5 | 010_potted_meat_can | 疊在別的物體上 | 成功（1） | OK | 22.7 | — | 失敗（6） |

## 同設定 240 題：LLaVA-NeXT 8B vs Qwen2.5-14B（GT 場景圖；2026-10-29）
8B 以正式設定重跑（plan_llava_g12 預設模型、--repetition-penalty 1.0、--lenient-json；其餘同 Qwen 正式結果）。輸出 `data/eval/llm_label_plan_stkb{3,4,5,6}_final_8b/`；
55 檔、0 錯誤。分母 240；排除項：無。
一致性：與 g12 重疊的 32 題（8 場），8B 各輪原文與 g12 逐輪相同 32/32、結果相同 32/32（寬鬆解析在 8B 240 題中用到 0 次）。

| 模型 | 240 題成功 | 被壓 80 | 疊在別的物體上 80 | 單獨 80 | 第一輪可行 | 總生成次數 | 耗時 s |
|---|---|---|---|---|---|---|---|
| LLaVA-NeXT 8B | **187（77.9%）** | 57 | 72 | 58 | 146 | 554 | 9132 |
| Qwen2.5-14B | **184（76.7%）** | 58 | 68 | 58 | 161 | 553 | 11211 |

逐題（8B→Qwen）：成→成 176、成→敗 11、敗→成 8、敗→敗 45。
失敗歸因：目標不可夾 8B 44、Qwen 44；目標 pick 未送幾何檢查（規劃層失敗）8B 9、Qwen 12；目標曾可夾卻失敗 皆 0。
- 第一輪可行：被壓題 Qwen 53/80、8B 19/80（8B 多靠回饋在後續輪修正）；疊在別的物體上 8B 69/80、Qwen 58/80。
- Qwen 用到寬鬆解析 95 輪；JSON 仍不可解析 Qwen 29 輪、8B 19 輪。
- 先前選 Qwen 的依據為 8 場 32 題（Qwen 28 vs 8B 25），該子集為刻意挑出失敗模式的場景，不代表全量；全量兩者成功數相近（187 vs 184）。

### 逐題（240 題）
| 組 | 場景 | 目標 | GT 名 | 類型 | 8B（生成次數） | Qwen（生成次數） | 8B 失敗歸因 | Qwen 失敗歸因 |
|---|---|---|---|---|---|---|---|---|
| stkb3 | 0001 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb3 | 0001 | O1 | 004_sugar_box | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0001 | O2 | 065-a_cups | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0002 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb3 | 0002 | O1 | 065-e_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0002 | O2 | 077_rubiks_cube | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0003 | O0 | 002_master_chef_can | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb3 | 0003 | O1 | 038_padlock | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0003 | O2 | 019_pitcher_base | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0004 | O0 | 002_master_chef_can | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb3 | 0004 | O1 | 065-c_cups | 疊在別的物體上 | 成功（1） | 失敗（6） | — | 目標 pick 未送幾何檢查 |
| stkb3 | 0004 | O2 | 042_adjustable_wrench | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0005 | O0 | 007_tuna_fish_can | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0005 | O1 | 065-a_cups | 疊在別的物體上 | 成功（1） | 失敗（6） | — | 目標 pick 未送幾何檢查 |
| stkb3 | 0005 | O2 | 038_padlock | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0006 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0006 | O1 | 009_gelatin_box | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0006 | O2 | 030_fork | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0007 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0007 | O1 | 065-g_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0007 | O2 | 006_mustard_bottle | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0008 | O0 | 036_wood_block | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0008 | O1 | 065-a_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0008 | O2 | 015_peach | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0009 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb3 | 0009 | O1 | 061_foam_brick | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0009 | O2 | 053_mini_soccer_ball | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0010 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0010 | O1 | 025_mug | 疊在別的物體上 | 成功（1） | 失敗（6） | — | 目標 pick 未送幾何檢查 |
| stkb3 | 0010 | O2 | 011_banana | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0011 | O0 | 026_sponge | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0011 | O1 | 004_sugar_box | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0011 | O2 | 065-c_cups | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0012 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb3 | 0012 | O1 | 065-h_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0012 | O2 | 065-f_cups | 單獨 | 成功（1） | 成功（2） | — | — |
| stkb3 | 0013 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb3 | 0013 | O1 | 007_tuna_fish_can | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0013 | O2 | 021_bleach_cleanser | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0014 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0014 | O1 | 065-j_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0014 | O2 | 052_extra_large_clamp | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0015 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb3 | 0015 | O1 | 002_master_chef_can | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0015 | O2 | 003_cracker_box | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0016 | O0 | 009_gelatin_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb3 | 0016 | O1 | 065-e_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0016 | O2 | 065-h_cups | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0017 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0017 | O1 | 065-h_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0017 | O2 | 025_mug | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0018 | O0 | 005_tomato_soup_can | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb3 | 0018 | O1 | 065-a_cups | 疊在別的物體上 | 成功（1） | 失敗（6） | — | 目標 pick 未送幾何檢查 |
| stkb3 | 0018 | O2 | 036_wood_block | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0019 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb3 | 0019 | O1 | 025_mug | 疊在別的物體上 | 成功（1） | 失敗（6） | — | 目標 pick 未送幾何檢查 |
| stkb3 | 0019 | O2 | 008_pudding_box | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0020 | O0 | 002_master_chef_can | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb3 | 0020 | O1 | 007_tuna_fish_can | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb3 | 0020 | O2 | 054_softball | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0001 | O0 | 003_cracker_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb4 | 0001 | O1 | 065-b_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0001 | O2 | 051_large_clamp | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb4 | 0001 | O3 | 021_bleach_cleanser | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0002 | O0 | 009_gelatin_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb4 | 0002 | O1 | 065-b_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0002 | O2 | 016_pear | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0002 | O3 | 019_pitcher_base | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb4 | 0003 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb4 | 0003 | O1 | 065-b_cups | 疊在別的物體上 | 成功（1） | 成功（3） | — | — |
| stkb4 | 0003 | O2 | 029_plate | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb4 | 0003 | O3 | 024_bowl | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb4 | 0004 | O0 | 009_gelatin_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb4 | 0004 | O1 | 077_rubiks_cube | 疊在別的物體上 | 成功（1） | 失敗（6） | — | 目標 pick 未送幾何檢查 |
| stkb4 | 0004 | O2 | 043_phillips_screwdriver | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0004 | O3 | 033_spatula | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0005 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb4 | 0005 | O1 | 061_foam_brick | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0005 | O2 | 065-i_cups | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0005 | O3 | 040_large_marker | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb4 | 0200 | O0 | 008_pudding_box | 被壓 | 成功（1） | 成功（2） | — | — |
| stkb4 | 0200 | O1 | 036_wood_block | 疊在別的物體上 | 成功（1） | 成功（2） | — | — |
| stkb4 | 0200 | O2 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb4 | 0200 | O3 | 010_potted_meat_can | 疊在別的物體上 | 失敗（6） | 成功（1） | 目標 pick 未送幾何檢查 | — |
| stkb4 | 0201 | O0 | 008_pudding_box | 被壓 | 失敗（6） | 成功（6） | 目標 pick 未送幾何檢查 | — |
| stkb4 | 0201 | O1 | 010_potted_meat_can | 疊在別的物體上 | 成功（2） | 成功（3） | — | — |
| stkb4 | 0201 | O2 | 036_wood_block | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0201 | O3 | 007_tuna_fish_can | 疊在別的物體上 | 失敗（6） | 失敗（6） | 目標 pick 未送幾何檢查 | 目標 pick 未送幾何檢查 |
| stkb4 | 0202 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（2） | — | — |
| stkb4 | 0202 | O1 | 002_master_chef_can | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0202 | O2 | 036_wood_block | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0202 | O3 | 065-c_cups | 疊在別的物體上 | 失敗（6） | 成功（1） | 目標 pick 未送幾何檢查 | — |
| stkb4 | 0203 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（2） | — | — |
| stkb4 | 0203 | O1 | 065-f_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0203 | O2 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb4 | 0203 | O3 | 065-g_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0204 | O0 | 009_gelatin_box | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0204 | O1 | 038_padlock | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0204 | O2 | 005_tomato_soup_can | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb4 | 0204 | O3 | 065-a_cups | 疊在別的物體上 | 失敗（6） | 成功（1） | 目標 pick 未送幾何檢查 | — |
| stkb5 | 0001 | O0 | 026_sponge | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb5 | 0001 | O1 | 038_padlock | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0001 | O2 | 065-c_cups | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0001 | O3 | 032_knife | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb5 | 0001 | O4 | 053_mini_soccer_ball | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb5 | 0002 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb5 | 0002 | O1 | 050_medium_clamp | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0002 | O2 | 006_mustard_bottle | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0002 | O3 | 029_plate | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb5 | 0002 | O4 | 025_mug | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0003 | O0 | 002_master_chef_can | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb5 | 0003 | O1 | 077_rubiks_cube | 疊在別的物體上 | 成功（1） | 失敗（6） | — | 目標 pick 未送幾何檢查 |
| stkb5 | 0003 | O2 | 055_baseball | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0003 | O3 | 040_large_marker | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb5 | 0003 | O4 | 014_lemon | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0004 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb5 | 0004 | O1 | 026_sponge | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0004 | O2 | 061_foam_brick | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0004 | O3 | 007_tuna_fish_can | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0004 | O4 | 065-j_cups | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0005 | O0 | 002_master_chef_can | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb5 | 0005 | O1 | 065-c_cups | 疊在別的物體上 | 成功（1） | 失敗（6） | — | 目標 pick 未送幾何檢查 |
| stkb5 | 0005 | O2 | 013_apple | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0005 | O3 | 017_orange | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0005 | O4 | 038_padlock | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0189 | O0 | 036_wood_block | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0189 | O1 | 005_tomato_soup_can | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0189 | O2 | 009_gelatin_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb5 | 0189 | O3 | 065-a_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0189 | O4 | 057_racquetball | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0190 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb5 | 0190 | O1 | 002_master_chef_can | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0190 | O2 | 007_tuna_fish_can | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb5 | 0190 | O3 | 065-c_cups | 疊在別的物體上 | 成功（1） | 失敗（6） | — | 目標 pick 未送幾何檢查 |
| stkb5 | 0190 | O4 | 031_spoon | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb5 | 0191 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb5 | 0191 | O1 | 065-c_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0191 | O2 | 036_wood_block | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb5 | 0191 | O3 | 065-d_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0191 | O4 | 003_cracker_box | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0192 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb5 | 0192 | O1 | 050_medium_clamp | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0192 | O2 | 002_master_chef_can | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb5 | 0192 | O3 | 065-f_cups | 疊在別的物體上 | 成功（1） | 成功（2） | — | — |
| stkb5 | 0192 | O4 | 016_pear | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0193 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb5 | 0193 | O1 | 065-d_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0193 | O2 | 002_master_chef_can | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb5 | 0193 | O3 | 005_tomato_soup_can | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb5 | 0193 | O4 | 065-j_cups | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0001 | O0 | 077_rubiks_cube | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb6 | 0001 | O1 | 065-a_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0001 | O2 | 030_fork | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0001 | O3 | 024_bowl | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0001 | O4 | 065-b_cups | 單獨 | 成功（1） | 成功（2） | — | — |
| stkb6 | 0001 | O5 | 006_mustard_bottle | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0002 | O0 | 003_cracker_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb6 | 0002 | O1 | 065-b_cups | 疊在別的物體上 | 成功（1） | 成功（3） | — | — |
| stkb6 | 0002 | O2 | 065-f_cups | 單獨 | 成功（1） | 成功（2） | — | — |
| stkb6 | 0002 | O3 | 077_rubiks_cube | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0002 | O4 | 016_pear | 單獨 | 成功（1） | 成功（2） | — | — |
| stkb6 | 0002 | O5 | 025_mug | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0003 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0003 | O1 | 007_tuna_fish_can | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0003 | O2 | 036_wood_block | 單獨 | 成功（1） | 成功（2） | — | — |
| stkb6 | 0003 | O3 | 026_sponge | 單獨 | 成功（1） | 成功（2） | — | — |
| stkb6 | 0003 | O4 | 014_lemon | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0003 | O5 | 005_tomato_soup_can | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0004 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb6 | 0004 | O1 | 009_gelatin_box | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0004 | O2 | 004_sugar_box | 單獨 | 成功（1） | 成功（2） | — | — |
| stkb6 | 0004 | O3 | 056_tennis_ball | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0004 | O4 | 050_medium_clamp | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0004 | O5 | 019_pitcher_base | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0005 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb6 | 0005 | O1 | 065-g_cups | 疊在別的物體上 | 成功（1） | 成功（3） | — | — |
| stkb6 | 0005 | O2 | 054_softball | 單獨 | 成功（1） | 成功（2） | — | — |
| stkb6 | 0005 | O3 | 044_flat_screwdriver | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0005 | O4 | 018_plum | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0005 | O5 | 052_extra_large_clamp | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0175 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb6 | 0175 | O1 | 065-c_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0175 | O2 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0175 | O3 | 065-a_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0175 | O4 | 012_strawberry | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0175 | O5 | 031_spoon | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0176 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0176 | O1 | 065-i_cups | 疊在別的物體上 | 成功（1） | 失敗（6） | — | 目標 pick 未送幾何檢查 |
| stkb6 | 0176 | O2 | 009_gelatin_box | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0176 | O3 | 061_foam_brick | 疊在別的物體上 | 失敗（6） | 成功（1） | 目標 pick 未送幾何檢查 | — |
| stkb6 | 0176 | O4 | 053_mini_soccer_ball | 單獨 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0176 | O5 | 025_mug | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0177 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0177 | O1 | 008_pudding_box | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0177 | O2 | 002_master_chef_can | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0177 | O3 | 007_tuna_fish_can | 疊在別的物體上 | 失敗（6） | 成功（1） | 目標 pick 未送幾何檢查 | — |
| stkb6 | 0177 | O4 | 056_tennis_ball | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0177 | O5 | 065-b_cups | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0178 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0178 | O1 | 065-d_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0178 | O2 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb6 | 0178 | O3 | 065-b_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0178 | O4 | 014_lemon | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0178 | O5 | 065-a_cups | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0179 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0179 | O1 | 002_master_chef_can | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0179 | O2 | 026_sponge | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0179 | O3 | 061_foam_brick | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0179 | O4 | 038_padlock | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0179 | O5 | 065-i_cups | 單獨 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0363 | O0 | 008_pudding_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb6 | 0363 | O1 | 036_wood_block | 疊在別的物體上 | 成功（1） | 成功（3） | — | — |
| stkb6 | 0363 | O2 | 026_sponge | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0363 | O3 | 004_sugar_box | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0363 | O4 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0363 | O5 | 025_mug | 疊在別的物體上 | 成功（1） | 失敗（6） | — | 目標 pick 未送幾何檢查 |
| stkb6 | 0364 | O0 | 008_pudding_box | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0364 | O1 | 065-e_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0364 | O2 | 009_gelatin_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb6 | 0364 | O3 | 061_foam_brick | 疊在別的物體上 | 失敗（6） | 成功（2） | 目標 pick 未送幾何檢查 | — |
| stkb6 | 0364 | O4 | 007_tuna_fish_can | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb6 | 0364 | O5 | 065-c_cups | 疊在別的物體上 | 成功（6） | 成功（1） | — | — |
| stkb6 | 0365 | O0 | 008_pudding_box | 被壓 | 成功（1） | 成功（2） | — | — |
| stkb6 | 0365 | O1 | 065-c_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0365 | O2 | 003_cracker_box | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0365 | O3 | 065-b_cups | 疊在別的物體上 | 成功（1） | 成功（2） | — | — |
| stkb6 | 0365 | O4 | 009_gelatin_box | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0365 | O5 | 077_rubiks_cube | 疊在別的物體上 | 成功（6） | 成功（1） | — | — |
| stkb6 | 0366 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0366 | O1 | 036_wood_block | 疊在別的物體上 | 成功（1） | 成功（3） | — | — |
| stkb6 | 0366 | O2 | 009_gelatin_box | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb6 | 0366 | O3 | 065-e_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0366 | O4 | 002_master_chef_can | 被壓 | 成功（2） | 成功（1） | — | — |
| stkb6 | 0366 | O5 | 065-b_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0367 | O0 | 071_nine_hole_peg_test | 被壓 | 失敗（6） | 失敗（6） | 目標不可夾 | 目標不可夾 |
| stkb6 | 0367 | O1 | 004_sugar_box | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0367 | O2 | 036_wood_block | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0367 | O3 | 065-c_cups | 疊在別的物體上 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0367 | O4 | 008_pudding_box | 被壓 | 成功（1） | 成功（1） | — | — |
| stkb6 | 0367 | O5 | 010_potted_meat_can | 疊在別的物體上 | 失敗（6） | 成功（1） | 目標 pick 未送幾何檢查 | — |

### 生成次數與耗時（240 題；平均 / 中位 / 最小 / 最大）
| 指標 | LLaVA-NeXT 8B | Qwen2.5-14B |
|---|---|---|
| 生成次數（全部題） | 2.31 / 1 / 1 / 6 | 2.30 / 1 / 1 / 6 |
| 生成次數（成功題） | 1.26 / 1 / 1 / 6 | 1.18 / 1 / 1 / 6 |
| 每題耗時 s（全部題） | 38.05 / 29.90 / 6.47 / 181.01 | 46.71 / 35.33 / 9.71 / 219.20 |
| 每題耗時 s（成功題） | 31.94 / 24.35 / 6.47 / 139.51 | 35.84 / 29.56 / 9.71 / 147.06 |
| 每題耗時 s（失敗題） | 59.60 / 56.84 / 25.87 / 181.01 | 82.45 / 76.92 / 50.89 / 219.20 |
| 每輪 LLM 生成 s | 6.86 / 5.94 / 3.77 / 14.90 | 11.30 / 10.96 / 7.13 / 23.74 |
| 每輪檢查 s（含 MoveIt） | 9.62 / 0.00 / 0.00 / 128.03 | 8.97 / 0.00 / 0.00 / 127.86 |
（每輪檢查中位數 0：多數輪為符號違規或同題 oracle 快取命中，不呼叫 MoveIt。失敗題皆生成 6 次。）
排除 44 題目標幾何不可夾後（分母 196）：8B 187/196（95.4%）、Qwen 184/196（93.9%）。

## 不可行任務（夾爪限制）另列，不算規劃失敗（2026-10-29；使用者確認）
使用者：「目標本身夾不起來是夾爪物理限制、不是規劃問題，不算規劃失敗」。判定（評分用，不改規劃流程；llm_label/eval_intrinsic_infeasible.py）：
候選＝兩個正式結果中失敗且該題所有輪次目標 grasp 皆不可夾的題（聯集 44 題，兩模型相同）；對目標做一次 grasp 檢查（exec/grasp_oracle_g12.py），
場上只留目標＋GT 支撐物、其餘移除 → 仍不可夾者為不可行任務。結果 44/44 不可行（44 題目標皆直接放在桌上，無支撐物）。
輸出 `data/eval/llm_label_plan_intrinsic_infeasible/result.json`。
WHY {'只有太寬': 35, '太寬＋找不到可夾高度/無IK等（細長或扁平物）': 9}
OBJ {'071_nine_hole_peg_test': 22, '019_pitcher_base': 3, '053_mini_soccer_ball': 3, '030_fork': 2, '052_extra_large_clamp': 2, '029_plate': 2, '024_bowl': 2, '040_large_marker': 2, '031_spoon': 2, '042_adjustable_wrench': 1, '003_cracker_box': 1, '051_large_clamp': 1, '032_knife': 1}
| 模型 | 規劃成功 | 規劃失敗 | 不可行任務（夾爪限制） | 規劃成功率（分母＝240−不可行） |
|---|---|---|---|---|
| LLaVA-NeXT 8B | 187 | 9 | 44 | 187/196（95.4%） |
| Qwen2.5-14B | 184 | 12 | 44 | 184/196（93.9%） |

## g14 第 1 步：pick 規則把 under 連到限制（2026-10-30）

**變因（唯一）**：`llm_label/plan_llava_g14.py`（commit 96511a2）＝ g12 只改 HEADER pick 規則一句：
`Only possible if no object is ontop_of <object>.` → `Only possible if no object is ontop_of <object>, i.e. <object> has no under(...) state.`
以 `--show-prompt` 驗證：stkb4_scene0200 4 題 × 2 模型的第一輪 prompt，把新句還原後與 g12 逐字相同（差異 0 行）。
其餘同正式結果（`--repetition-penalty 1.0 --lenient-json`、oracle grasp_oracle_g12、GT 場景圖 llm_label_sg_perview）。

**題目**：正式結果中含規劃失敗題的 18 場、80 題（以場為單位，同場其他題一併跑）。不可行任務沿用 `llm_label_plan_intrinsic_infeasible/result.json`，本子集含 11 題（排除；兩版皆未成功）。分母＝可行 69 題。
輸出：`data/eval/llm_label_plan_stkb{3,4,5,6}_g14_{8b,qwen}/`；log `data/eval/llm_label_plan_g14_logs/step1.log`；0 Traceback。
比較基準：同 18 場的 `_final_{8b,qwen}`（g12）。

| 模型 | 版本 | 成功（/69） | 單獨 | 疊在上面 | 被壓 | 成→成 | 成→敗 | 敗→成 | 敗→敗 |
|---|---|---|---|---|---|---|---|---|---|
| 8B | final（g12） | 60 | 14/14 | 23/31 | 23/24 | — | — | — | — |
| 8B | g14 | 60 | 14/14 | 23/31 | 23/24 | 59 | 1 | 1 | 8 |
| Qwen | final（g12） | 57 | 14/14 | 19/31 | 24/24 | — | — | — | — |
| Qwen | g14 | 46 | 14/14 | 8/31 | 24/24 | 46 | 11 | 0 | 12 |

- 8B：淨變化 0。敗→成 stkb6_scene0364 O3；成→敗 stkb5_scene0190 O3。其餘 8 題仍敗：7 題先 pick 支撐物、stkb4_scene0201 O0 幾何失敗 1 題。
- Qwen：成→敗 11 題，全部是「疊在上面」類（stkb4 0200 O3、0202 O3、0204 O3；stkb6 0176 O3、0177 O3、0363 O3、0364 O3、0364 O5、0367 O1、0367 O3、0367 O5），6 輪皆 symbolic。
- 第一輪推理原文（chain_of_thought）：
  - Qwen final stkb4_scene0200 O3：「O2 is under O3 and O3 is ontop_of O2 -> pick O3」
  - Qwen g14 同題：「O2 is under O3 and O3 is ontop_of O2 -> pick O3 directly is not possible -> first pick O2 and place it on the table」
  - Qwen g14 stkb6_scene0367 O1：「O0 is under O1 and O0 needs to be placed on the table first」
  - 即這 2 題 Qwen 在 g14 把「目標帶 ontop_of」當成不能直接拿（新句寫的是帶 under 不能拿）。其他題未逐題讀。
- 結論（僅限此 80 題子集）：此改法 8B 無效、Qwen 變差 11 題；未跑第 2 步（其餘 37 場）。

## g15：prompt 用詞 ontop_of → on_top_of（2026-10-30）

**變因（唯一）**：`llm_label/plan_llava_g15.py`（commit 5f25d88）＝ g12，送進模型的 prompt 全文 `ontop_of` → `on_top_of`（HEADER、範例、場景圖、trace 回饋，共 44 處）；pick 規則用 g12 原句（不含 g14 句）。
以 `--show-prompt` 驗證：stkb4_scene0200 4 題 × 2 模型，g15 prompt 把 on_top_of 換回後與 g12 逐字相同（差異 0 行），g15 中 ontop_of 0 次。檢查器與 oracle 不改。
題目、不可行排除、分母、基準同 g14 第 1 步（18 場 80 題；不可行 11 題排除；分母 69）。輸出 `data/eval/llm_label_plan_stkb{3,4,5,6}_g15_{8b,qwen}/`；log `data/eval/llm_label_plan_g14_logs/g15.log`；0 Traceback。

| 模型 | 版本 | 成功（/69） | 單獨 | 疊在上面 | 被壓 | 成→成 | 成→敗 | 敗→成 | 敗→敗 |
|---|---|---|---|---|---|---|---|---|---|
| 8B | final（g12） | 60 | 14/14 | 23/31 | 23/24 | — | — | — | — |
| 8B | g15 | 62 | 14/14 | 25/31 | 23/24 | 60 | 0 | 2 | 7 |
| Qwen | final（g12） | 57 | 14/14 | 19/31 | 24/24 | — | — | — | — |
| Qwen | g15 | 58 | 14/14 | 20/31 | 24/24 | 53 | 4 | 5 | 7 |

- 8B 敗→成：stkb6_scene0364 O3、stkb6_scene0367 O5。仍敗 7 題：6 題第 1 輪 CoT「O2 is under O3 -> pick O2」、stkb4_scene0201 O0 幾何失敗。
- Qwen 敗→成：stkb3_0004 O1、stkb4_0004 O1、stkb4_0201 O3、stkb5_0003 O1、stkb5_0005 O1；成→敗：stkb4_0202 O3、stkb4_0204 O3、stkb6_0364 O3、stkb6_0364 O5。

**第 1 輪 chain_of_thought 用詞統計**（「疊在上面」類 31 題、同 18 場；regex 比對，非人工標註）：
「寫反」＝出現「O<支撐> … is <詞> O<目標>」；「寫對」＝「O<目標> … is <詞> O<支撐>」；nothing＝「nothing is <詞> O<目標>」。

| 模型 | 版本 | 寫反 | 寫對 | nothing | 第 1 輪先拿目標 | 第 1 輪先拿支撐 | 最終成功 |
|---|---|---|---|---|---|---|---|
| 8B | final | 0 | 0 | 22 | 22 | 9 | 23 |
| 8B | g14 | 0 | 0 | 23 | 22 | 9 | 23 |
| 8B | g15 | 0 | 0 | 25 | 24 | 7 | 25 |
| Qwen | final | 5 | 14 | 8 | 15 | 12 | 19 |
| Qwen | g14 | 1 | 10 | 3 | 6 | 23 | 8 |
| Qwen | g15 | 10 | 7 | 9 | 16 | 11 | 20 |

- 8B 從不寫出 on 關係句；先拿支撐物的題，CoT 皆為「O<支撐> is under O<目標> -> pick O<支撐>」。
- Qwen 會把方向寫反（例 g15 stkb3_0005 O1：「O0 (tuna fish can) is on_top_of O1」，場景圖是 O1 on_top_of O0）；g15 寫反 10 題 > final 5 題。
- 結論（僅限此 80 題子集）：改用詞 8B +2、Qwen +1（+5/−4），未改變「疊在上面」類是主要失敗的情況。未跑其餘 37 場。

## 不可行任務診斷：扁平物與 cracker_box 為何判不可夾（2026-10-30）

來源：`llm_label/diag_infeasible_height.py`（離線，同 oracle 公式）＋ 以 `grasp_oracle_g12.py` 重跑 grasp（present＝只有目標，同 eval_intrinsic_infeasible）讀每個候選的 attempts。未跑 Webots。
指墊最低點允許範圍＝[TABLE_CLEAR 5 mm, 物體頂面 − MIN_OVERLAP 10 mm]（開爪狀態計算）。

| 場景 物體 | 物體高 cm | 允許範圍 mm | 連續上抬有合法高度 | 5 mm 步進後在範圍內的候選 | oracle 最終 |
|---|---|---|---|---|---|
| stkb3_0004 O2 adjustable_wrench | 1.46 | 5.0~4.6 | 否（7/7） | 0/7 | 無夾取高度 7 |
| stkb3_0006 O2 fork | 1.59 | 5.0~5.9 | 是（7/7） | 0/7（步進跳過 0.9 mm 範圍） | 無夾取高度 7 |
| stkb6_0001 O2 fork | 1.59 | 5.0~5.9 | 是（7/7） | 0/7（同上） | 無夾取高度 7 |
| stkb4_0005 O3 large_marker | 1.89 | 5.0~8.9 | 是（7/7） | 4/7 | 無夾取高度 7 |
| stkb5_0003 O3 large_marker | 1.89 | 5.0~8.9 | 是（7/7） | 4/7 | 無夾取高度 7 |
| stkb5_0001 O3 knife | 2.26 | 5.0~12.6 | 是（7/7） | 7/7 | 無夾取高度 5、failed 1、no_ik 1 |
| stkb5_0190 O4 spoon | 2.09 | 5.0~10.9 | 是（7/7） | 7/7 | 無夾取高度 4、failed 1、no_ik 2 |
| stkb6_0175 O5 spoon | 2.09 | 5.0~10.9 | 是（7/7） | 7/7 | no_ik 4、無夾取高度 3 |
| stkb3_0015 O2 cracker_box | 21.34 | 5.0~203.4 | 是（7/7） | 7/7 | failed 6（皆 prep_no_ik／1 個 robot 自碰撞）、no_ik 1 |

- 高度在範圍內的候選（marker、knife、spoon）：oracle attempts 皆為 closing_contact（合爪到 finger 0.10–0.25 rad 時碰桌），接觸對全為 left/right_inner_finger_pad ↔ table_link（marker 14、knife 22、spoon 16 筆）；上抬 5 mm 重試，直到超過「重疊 1 cm」上限 → 判無夾取高度。
  即：開爪時指墊離桌 ≥ 5 mm，合爪途中指墊碰到桌面。桌面淨空只在開爪姿態檢查。
- fork：連續上抬存在合法高度，但 5 mm 步進跳過 0.9 mm 範圍（程式步距造成）。改細步距後會不會也在合爪時碰桌【待驗證】。
- wrench：物體 1.46 cm < 5 mm + 10 mm，規則下無解。
- cracker_box：高度沒問題；失敗在預備點（夾取點沿接近方向後退 0.1 m）無 IK 解。
