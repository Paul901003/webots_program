# g17（T2：Put A on B）實作驗證與 2 場試跑（2026-11-08，FCL＋nodup，ROS_DOMAIN_ID=59）

規格：使用者 2026-11-08 逐項確認（對話紀錄）。程式：`llm_label/t2_tasks_g17.py`、`plan_llava_g17.py`、`plan_check_g17.py`、
`exec/grasp_g17.py`、`exec/grasp_oracle_g17.py`、`exec/live_demo_g17.py`（未跑）。腳本：`scripts/`。

## 1. 題目（t2_tasks_g17.py → data/eval/llm_label_tasks_t2_g17/tasks.json）
55 場（g12 正式結果 stkb3 20/stkb4 10/stkb5 10/stkb6 15）；底座 10 種（55 場 GT on 中曾為支撐物）：
master_chef_can、cracker_box、tomato_soup_can、tuna_fish_can、pudding_box、gelatin_box、sponge、wood_block、nine_hole_peg_test、rubiks_cube。
**331 題**（stkb3 36、stkb4 42、stkb5 73、stkb6 180）；起始狀況 B_covered 155、both_clear 69、both_covered 60、A_covered 26、A_under_B 21。
不依可夾性過濾（之前 269 題用 Bullet 時代「44 不可夾」清單過濾，使用者決定不用）。

## 2. 實作中的發現與處理
- 入口點：原始網格對凹物體不成立（stkb3_scene0004 065-c_cups 14 候選中 10 個 dc 為負，射線穿杯口打到杯底內側，例 −26.8 mm；凸包 31.9 mm）。
  使用者決定入口點用凸包（只當深度基準，碰撞全原始網格）。`scripts/entry_check.py`。
- toolSlot（Webots 鏈，IK 用）→tool0（MoveIt）轉換在 4 個姿態差 6.9e-4（兩套運動學差，同 moveit_fcl_dup_urdf RESULT §4 量級）；取平均。
- 放置 0.1 mm 間隙 < 運動學差：未精修時 place(O1,table) 放置姿態 O1↔table_link 深度 0 被判碰撞；改為放置 tool0 目標＝夾取時 MoveIt tool0＋dd、
  Webots IK 解再以 MoveIt FK 精修（refine_moveit）→ 放下位置誤差 8.4e-9 m、1.1e-8 m。
- 合爪指墊前移 Δ（FK）：finger 0/0.1/0.2/0.3/0.4/0.5/0.6/0.7 rad → 0.05/6.12/11.37/15.75/19.20/21.70/23.22/23.75 mm；淨寬 128.53→−0.18 mm。

## 3. 檢查器自我測試（scripts/g17_checker_test.py，stkb3_scene0004）
| 計畫 | 目標 | 結果 | 回饋 |
|---|---|---|---|
| pick(O0) | O0 on O2 | OK 不可行 | O1 is ontop_of O0 |
| pick(O1) pick(O0) | O0 on O2 | OK 不可行 | the gripper holds O1 |
| pick(O2) place(O2,O0) | O2 on O0 | 測試設計錯（O2 扳手不可夾，未到 place）；改假 oracle 單測 step：place(O2,O0) → "O1 is ontop_of O0"、未呼叫 oracle：OK |
| place(O1,table) | O1 on O2 | OK | the gripper holds nothing |
| pick(O1) place(O1,O1) | O1 on O2 | OK format | destination must be ... |
| pick(O1) place(O1,O9) | O1 on O2 | OK format | destination must be ... |
| pick(O1) place(O1,table) | O1 on O0 | OK goal_not_reached | (Task: O1 is not ontop_of O0) |
| pick(O1) place(O1,table) pick(O0) place(O0,O1) | O0 on O1 | OK 可行，4 步軌跡（RRT 41/34/83/24 點） | — |

## 4. 夾入深度驗證（scripts/g17_depth_check.py；第一深度＝合爪指墊中點到質心、不上抬、HOME 起 IK）
| 場景 | 物體 | 候選 | 目標深度 s (mm) | FK 指墊中點深度 (mm) | 差 (mm) | 質心在指墊範圍內 |
|---|---|---|---|---|---|---|
| stkb3_scene0001 | O0 008_pudding_box | θ90 short 寬 89.5 mm fc 0.235 Δ 13.0 mm | 17.9 | 18.0 | +0.07 | 是 |
| stkb3_scene0001 | O1 004_sugar_box | θ90 short 寬 44.4 mm fc 0.475 Δ 21.2 mm | 90.4 | 90.5 | +0.01 | 是 |
| stkb3_scene0001 | O2 065-a_cups | θ90 short 寬 47.7 mm fc 0.458 Δ 20.8 mm | 28.1 | 28.2 | +0.10 | 是 |
| stkb3_scene0002 | O0 008_pudding_box | θ90 short 寬 89.5 mm fc 0.235 Δ 13.0 mm | 17.9 | 18.0 | +0.11 | 是 |
| stkb3_scene0002 | O1 065-e_cups | θ90 short 寬 65.9 mm fc 0.364 Δ 18.1 mm | 39.1 | 39.2 | +0.09 | 是 |
| stkb3_scene0002 | O2 077_rubiks_cube | θ90 short 寬 57.9 mm fc 0.405 Δ 19.3 mm | 27.8 | 28.0 | +0.16 | 是 |
| stkb3_scene0003 | O0 002_master_chef_can | θ90 short 寬 99.8 mm fc 0.176 Δ 10.2 mm | 70.0 | 70.1 | +0.11 | 是 |
| stkb3_scene0003 | O1 038_padlock | θ90 short 寬 53.7 mm fc 0.427 Δ 20.0 mm | 13.2 | 13.3 | +0.07 | 是 |
| stkb3_scene0003 | O2 019_pitcher_base | 兩軸都太寬 | — | — | — | — |
| stkb3_scene0004 | O0 002_master_chef_can | θ90 short 寬 99.8 mm fc 0.176 Δ 10.2 mm | 69.9 | 69.9 | +0.05 | 是 |
注意：上抬 dlt 會使實際深度偏離（stkb3_scene0004 O1 θ60 上抬 5 mm：目標 36.8 mm、FK 32.7 mm）。

## 5. 試跑 2 場 8 題（data/eval/llm_label_plan_stkb_g17_8b_pilot/）
| 場景 | 題目 | 起始狀況 | 參考解 | 參考解失敗原因 | LLM | 輪數 |
|---|---|---|---|---|---|---|
| stkb3_scene0015 | O2 cracker_box → O0 pudding_box | B_covered | 可行 | — | 失敗 | 6 |
| stkb3_scene0015 | O0 pudding_box → O1 master_chef_can | A_under_B | 可行 | — | 失敗 | 6 |
| stkb3_scene0015 | O2 cracker_box → O1 master_chef_can | both_clear | 可行 | — | **成功** | 2 |
| stkb3_scene0015 | O0 pudding_box → O2 cracker_box | A_covered | 不可行 | place(O0,O2) 放置姿態無 IK | 失敗 | 6 |
| stkb3_scene0015 | O1 master_chef_can → O2 cracker_box | both_clear | 不可行 | place(O1,O2) 放置姿態無 IK | 失敗 | 6 |
| stkb3_scene0006 | O2 fork → O0 nine_hole_peg_test | B_covered | 不可行 | place(O1,table) 放置姿態無 IK | 失敗 | 6 |
| stkb3_scene0006 | O0 nine_hole_peg_test → O1 gelatin_box | A_under_B | 不可行 | place(O1,table) 放置姿態無 IK | 失敗 | 6 |
| stkb3_scene0006 | O2 fork → O1 gelatin_box | both_clear | 不可行 | pick(O2) 太寬／無夾取高度 | 失敗 | 6 |
LLM 成功：全部 1/8；參考解可行者 1/3。44 輪中 17 輪輸出到 800 token 上限（重複 environment_before 迴圈），計畫欄仍解析得到。
觀察（數據）：
- 3 題（scene0015 第 1、2、4 題）LLM 6 輪計畫幾乎不變，忽略回饋 "O1 is ontop_of O0"；第 1 題的 chain_of_thought 寫 "nothing is ontop_of O0"（與場景圖矛盾）。
- scene0006 place(O1,table)：spot_far 選的位置放下後質心水平距底座 1.048 m（世界 (0.629,−0.196)）——工作空間球（中心 (0.35,0,0)、r 0.35）
  最遠可到距底座約 1.1 m，超過 UR5e 可達範圍（約 0.85 m，規格值，未在此驗證）。g12 不檢查 place 運動所以沒暴露。
- scene0015 O2 cracker_box 質心距底座水平 0.853 m，放到它上面無 IK（是否因可達範圍：待驗證）。

## 6. 空位修正（使用者 2026-11-08：選到手臂到不了的位置＝選錯）
oracle 改為：候選格子與排序同 g12 spot_far（grasp_g17.spots_ordered；第一名與 spot_far 不同則 raise），依序做完整放置運動檢查，第一個通過者為空位；全不通過才 no_spot。
驗證（scripts/g17_spot_test.py，pick(O1)→place(O1,table)）：

| 場景 | 候選格數 | 通過的名次 | 放下後距底座 | 前 8 名結果（距底座 m） | 耗時 |
|---|---|---|---|---|---|
| stkb3_scene0006 | 668 | 31（第 32 個） | 0.414 m | 0–7 名皆 no_ik（1.048、1.064、1.032、1.028、1.078、1.044、1.061、1.076） | 39.4 s |
| stkb3_scene0004 | 764 | 0（第 1 個） | 0.781 m | 0 名 ok（0.781） | 8.2 s |
試跑 §5 的資料是修正前跑的，scene0006 三題的參考解結果因此失效，需重跑。

## 7. 重跑試跑（空位修正後；data/eval/llm_label_plan_stkb_g17_8b_pilot2/）
| 場景 | 題目 | 起始狀況 | 參考解 | 參考解卡在哪 | LLM | 輪數 | 前次（§5）參考解/LLM |
|---|---|---|---|---|---|---|---|
| stkb3_scene0015 | O2 cracker_box → O0 pudding_box | B_covered | 可行 | — | 失敗 | 6 | 可行/失敗 |
| stkb3_scene0015 | O0 pudding_box → O1 master_chef_can | A_under_B | 可行 | — | 失敗 | 6 | 可行/失敗 |
| stkb3_scene0015 | O2 cracker_box → O1 master_chef_can | both_clear | 可行 | — | 成功 | 2 | 可行/成功 |
| stkb3_scene0015 | O0 pudding_box → O2 cracker_box | A_covered | 不可行 | place(O0,O2) 放置姿態無 IK | 失敗 | 6 | 不可行（同因）/失敗 |
| stkb3_scene0015 | O1 master_chef_can → O2 cracker_box | both_clear | 不可行 | place(O1,O2) 放置姿態無 IK | 失敗 | 6 | 不可行（同因）/失敗 |
| stkb3_scene0006 | O2 fork → O0 nine_hole_peg_test | B_covered | 不可行 | place(O1,table) 現在通過；pick(O2 fork) 太寬／無夾取高度 | 失敗 | 6 | 不可行（place 無 IK）/失敗 |
| stkb3_scene0006 | O0 nine_hole_peg_test → O1 gelatin_box | A_under_B | 不可行 | place(O1,table) 現在通過；pick(O0) 太寬 | 失敗 | 6 | 不可行（place 無 IK）/失敗 |
| stkb3_scene0006 | O2 fork → O1 gelatin_box | both_clear | 不可行 | pick(O2 fork) 太寬／無夾取高度 | 失敗 | 6 | 不可行（同因）/失敗 |
LLM 成功：全部 1/8；參考解可行者 1/3。44 輪中 16 輪輸出到 800 token 上限。
參考解可行但 LLM 失敗的 2 題（0015 第 1、2 題）：6 輪計畫不變，未照回饋 "O1 is ontop_of O0" 先移走 O1。
0006 O2→O0 第 2–4 輪 LLM 有先移走 O1（place(O1,table) 通過），但 fork 本身不可夾。

## 8. 加範例 3 後試跑（--example-t2；data/eval/llm_label_plan_stkb_g17_8b_pilot3/）
範例 3：stkb3_scene0021「Put O0 (wood block) on O1 (tuna fish can)」（A 壓在 B 下）；原定「Put O2 (hammer) on O0」因 hammer 不可夾（the object is wider than the gripper opening）不能用，
該場景無其他 B_covered 組合。驗證（scripts/g17_ex3_verify.py）：失敗計畫回饋 = 範例 trace 原句；正確計畫 g17 檢查器可行（27 s）；開跑時再驗一次（build_meta.example3_check）。

| 場景 | 題目 | 起始狀況 | 參考解 | LLM 試跑3 | 輪數 | LLM 試跑2（§7） | 輪數 |
|---|---|---|---|---|---|---|---|
| stkb3_scene0015 | O2 cracker_box → O0 pudding_box | B_covered | 可行 | 失敗 | 6 | 失敗 | 6 |
| stkb3_scene0015 | O0 pudding_box → O1 master_chef_can | A_under_B | 可行 | **成功** | 2 | 失敗 | 6 |
| stkb3_scene0015 | O2 cracker_box → O1 master_chef_can | both_clear | 可行 | 成功 | 1 | 成功 | 2 |
| stkb3_scene0015 | O0 pudding_box → O2 cracker_box | A_covered | 不可行 | 失敗 | 6 | 失敗 | 6 |
| stkb3_scene0015 | O1 master_chef_can → O2 cracker_box | both_clear | 不可行 | 失敗 | 6 | 失敗 | 6 |
| stkb3_scene0006 | O2 fork → O0 nine_hole_peg_test | B_covered | 不可行 | 失敗 | 6 | 失敗 | 6 |
| stkb3_scene0006 | O0 nine_hole_peg_test → O1 gelatin_box | A_under_B | 不可行 | 失敗 | 6 | 失敗 | 6 |
| stkb3_scene0006 | O2 fork → O1 gelatin_box | both_clear | 不可行 | 失敗 | 6 | 失敗 | 6 |
LLM 成功：全部 2/8（試跑2 1/8）；參考解可行者 2/3（試跑2 1/3）。39 輪中 14 輪輸出到 800 token 上限。
- 0015 第 1 題（B_covered）6 輪計畫仍不變：pick(O2) place(O2,O0)，未先移走 O1。
- 0015 第 2 題（A_under_B）第 2 輪照回饋先移走 O1 後通過；與範例 3 同題型（是否只是照抄範例：待驗證，n=1）。
- 0015 第 4 題（A_covered，參考解不可行）第 2–3 輪有先移走 O1，失敗在 place(O0,O2) 無 IK。
- 0015 第 3 題（both_clear）第 1 輪即通過，但多做了不必要的 pick(O1) place(O1,table)。
- n=8 太小，題目間差異不能當結論。
