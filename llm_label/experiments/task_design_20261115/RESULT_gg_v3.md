# G-G 規劃結果：正式題目 v3（540 題）

腳本：`llm_label/experiments/task_design_20261115/summarize_gg_v3.py`（定義與斷言見檔首）。

## 設定

| 項目 | 內容 |
|---|---|
| 題目 | `data/eval/llm_label_tasks_formal_k20_v3/tasks.json`（540 題、27 格 × 20；v2 中 1 題篩題判錯換成同格下一題，見下） |
| 場景圖（給 LLM） | GT 場景圖 v2 文字（`sp_names_formal_v2.sg_text_v2`；只有指令提到的節點帶名稱，其他 obj1…） |
| LLM | Qwen/Qwen2.5-14B-Instruct，bnb 4bit nf4，遠端 RTX 5090；greedy、max_new 800；最多 6 輪（回饋重規劃） |
| 檢查器 | official 鏈：`plan_check_g17s_fast_round_official`＋`llm_label/exec/grasp_oracle_formal.py`（同篩題） |
| move_group | `planning_camfix_nodup_validate_lvsf_totg_launch.py`，LLM_LVSF=3.6e-4、LLM_TOTG_PATH_TOL=0.01 |
| 結果檔 | 539 題 `data/eval/llm_label_plan_formal_gg_v2/`；1 題 `data/eval/llm_label_plan_formal_gg_v3/` |
| 排除場景 | nb6_scene0111、nb6_scene0056（`EXCLUDED_SCENES.json`；出題時已排除） |

**總計：最後答對 494／540（91.5%）。** 限制：題目只依 GT 篩過「參考解可行」，參考解只是一種解法（TASK_SPEC §6）；每題只跑 1 次。

## 依組

| 組 | 題數 | 最後答對 | 第 1 輪答對 | 任一輪可執行 | 平均輪數 |
|---|---|---|---|---|---|
| nb | 80 | 80 | 76 | 80 | 1.07 |
| occb | 80 | 78 | 76 | 78 | 1.19 |
| stkb | 380 | 336 | 138 | 363 | 2.31 |
| **全部** | 540 | 494 | 290 | 521 | 1.96 |

## 依格（組｜條件｜N）

| 格 | 題數 | 最後答對 | 第 1 輪答對 | 任一輪可執行 | 平均輪數 |
|---|---|---|---|---|---|
| nb｜both_clear｜N3 | 20 | 20 | 20 | 20 | 1.00 |
| nb｜both_clear｜N4 | 20 | 20 | 19 | 20 | 1.05 |
| nb｜both_clear｜N5 | 20 | 20 | 19 | 20 | 1.05 |
| nb｜both_clear｜N6 | 20 | 20 | 18 | 20 | 1.20 |
| occb｜both_clear｜N3 | 20 | 20 | 20 | 20 | 1.00 |
| occb｜both_clear｜N4 | 20 | 20 | 20 | 20 | 1.00 |
| occb｜both_clear｜N5 | 20 | 19 | 18 | 19 | 1.30 |
| occb｜both_clear｜N6 | 20 | 19 | 18 | 19 | 1.45 |
| stkb｜A_covered｜N3 | 20 | 20 | 11 | 20 | 1.65 |
| stkb｜A_covered｜N4 | 20 | 18 | 9 | 20 | 2.05 |
| stkb｜A_covered｜N5 | 20 | 20 | 6 | 20 | 1.70 |
| stkb｜A_covered｜N6 | 20 | 17 | 7 | 18 | 2.25 |
| stkb｜A_under_B｜N3 | 20 | 19 | 11 | 20 | 1.65 |
| stkb｜A_under_B｜N4 | 20 | 20 | 14 | 20 | 1.30 |
| stkb｜A_under_B｜N5 | 20 | 20 | 12 | 20 | 1.40 |
| stkb｜A_under_B｜N6 | 20 | 20 | 8 | 20 | 1.65 |
| stkb｜B_covered｜N3 | 20 | 18 | 0 | 18 | 2.50 |
| stkb｜B_covered｜N4 | 20 | 15 | 0 | 18 | 3.15 |
| stkb｜B_covered｜N5 | 20 | 16 | 2 | 19 | 2.75 |
| stkb｜B_covered｜N6 | 20 | 11 | 0 | 17 | 3.95 |
| stkb｜both_clear｜N3 | 20 | 20 | 18 | 20 | 1.10 |
| stkb｜both_clear｜N4 | 20 | 18 | 14 | 20 | 1.75 |
| stkb｜both_clear｜N5 | 20 | 17 | 15 | 18 | 1.85 |
| stkb｜both_clear｜N6 | 20 | 13 | 11 | 18 | 2.95 |
| stkb｜both_covered｜N4 | 20 | 20 | 0 | 20 | 3.15 |
| stkb｜both_covered｜N5 | 20 | 18 | 0 | 20 | 3.35 |
| stkb｜both_covered｜N6 | 20 | 16 | 0 | 17 | 3.80 |

## 依描述類型

| 類型 | 題數 | 最後答對 | 第 1 輪答對 | 任一輪可執行 | 平均輪數 | 答錯 |
|---|---|---|---|---|---|---|
| name | 259 | 256 | 176 | 256 | 1.53 | 3 |
| support | 111 | 76 | 19 | 99 | 3.35 | 35 |
| direction | 130 | 124 | 62 | 127 | 1.82 | 6 |
| conj | 20 | 18 | 14 | 19 | 1.75 | 2 |
| neg | 20 | 20 | 19 | 20 | 1.05 | 0 |

## 答錯的 46 題

「拿過 A」＝6 輪中任一輪計畫有 pick(A)；為否者為認錯物體（6 輪都沒拿正確的 A）。原因分類（第 3 項）尚未做。

| # | 格 | 場景 | 類型 | 指令 | A 的 id | 任一輪可執行 | 拿過 A | 最後一輪回饋（前 120 字） |
|---|---|---|---|---|---|---|---|---|
| 1 | occb｜both_clear｜N5 | occb5_scene0026 | direction | Put the object in front of the golf ball on the pudding box. | obj3 | 否 | 是 | pick(obj2)(Success), place(obj2, table)(Success), pick(obj3)(Success), place(obj3, table)(Success), pick(obj1)(Failed be |
| 2 | occb｜both_clear｜N6 | occb6_scene0164 | conj | Put the object that is to the right of the softball and behind the mustard bottle on the potted meat can. | obj3 | 否 | 否 | pick(softball)(Success), place(softball, table)(Success), pick(obj2)(Failed because no IK solution exists for the graspi |
| 3 | stkb｜both_clear｜N4 | stkb4_scene0323 | support | Put the object on top of the pudding box on the tomato soup can. | obj2 | 是 | 是 | pick(tomato_soup_can)(Success), place(tomato_soup_can, table)(Success), pick(obj2)(Success), place(obj2, table)(Success) |
| 4 | stkb｜both_clear｜N4 | stkb4_scene0160 | support | Put the object on top of the wood block on the pudding box. | obj1 | 是 | 是 | （可執行，未達目標） |
| 5 | stkb｜both_clear｜N5 | stkb5_scene0246 | support | Put the object on top of the rubiks cube on the foam brick. | obj3 | 否 | 是 | pick(obj3)(Success), place(obj3, table)(Success), pick(obj2)(Success), place(obj2, table)(Success), pick(obj1)(Failed be |
| 6 | stkb｜both_clear｜N5 | stkb5_scene0363 | support | Put the object on top of the tuna fish can on the potted meat can. | obj3 | 否 | 是 | pick(obj3)(Success), place(obj3, table)(Success), pick(obj2)(Success), place(obj2, table)(Success), pick(obj3)(Success), |
| 7 | stkb｜both_clear｜N5 | stkb5_scene0327 | support | Put the object on top of the tuna fish can on the pudding box. | obj1 | 是 | 是 | （可執行，未達目標） |
| 8 | stkb｜both_clear｜N6 | stkb6_scene0419 | support | Put the object on top of the pudding box on the foam brick. | obj3 | 否 | 是 | pick(obj3)(Success), place(obj3, table)(Success), pick(obj1)(Failed because obj2 is ontop_of obj1), place(obj1, pudding_ |
| 9 | stkb｜both_clear｜N6 | stkb6_scene0206 | support | Put the object on top of the nine hole peg test on the master chef can. | obj2 | 否 | 是 | pick(master_chef_can)(Success), place(master_chef_can, table)(Success), pick(obj2)(Success), place(obj2, table)(Success) |
| 10 | stkb｜both_clear｜N6 | stkb6_scene0026 | direction | Put the object in front of the baseball on the rubiks cube. | obj4 | 是 | 否 | （可執行，未達目標） |
| 11 | stkb｜both_clear｜N6 | stkb6_scene0325 | support | Put the object on top of the pudding box on the foam brick. | obj3 | 是 | 是 | pick(obj3)(Success), place(obj3, table)(Success), pick(pudding_box)(Success), place(pudding_box, foam_brick)(Success), p |
| 12 | stkb｜both_clear｜N6 | stkb6_scene0539 | support | Put the object on top of the wood block on the master chef can. | obj2 | 是 | 是 | （可執行，未達目標） |
| 13 | stkb｜both_clear｜N6 | stkb6_scene0207 | support | Put the object on top of the nine hole peg test on the rubiks cube. | obj3 | 是 | 是 | （可執行，未達目標） |
| 14 | stkb｜both_clear｜N6 | stkb6_scene0249 | support | Put the object on top of the nine hole peg test on the tomato soup can. | obj2 | 是 | 是 | （可執行，未達目標） |
| 15 | stkb｜A_covered｜N4 | stkb4_scene0255 | support | Put the object under the cups on the master chef can. | obj2 | 是 | 是 | pick(cups)(Success), place(cups, table)(Success), pick(obj2)(Success), place(obj2, table)(Success), pick(master_chef_can |
| 16 | stkb｜A_covered｜N4 | stkb4_scene0249 | support | Put the object under the cups on the tomato soup can. | obj2 | 是 | 否 | （可執行，未達目標） |
| 17 | stkb｜A_covered｜N6 | stkb6_scene0296 | direction | Put the object in front of the sugar box on the rubiks cube. | obj3 | 否 | 否 | pick(obj2)(Success), place(obj2, table)(Success), pick(obj1)(Failed because the object is wider than the gripper opening |
| 18 | stkb｜A_covered｜N6 | stkb6_scene0185 | support | Put the object under the cups on the rubiks cube. | obj3 | 否 | 是 | pick(obj2)(Success), place(obj2, table)(Success), pick(cups)(Success), place(cups, table)(Success), pick(obj3)(Success), |
| 19 | stkb｜A_covered｜N6 | stkb6_scene0220 | direction | Put the object in front of the nine hole peg test on the tomato soup can. | obj2 | 是 | 否 | （可執行，未達目標） |
| 20 | stkb｜B_covered｜N3 | stkb3_scene0092 | name | Put the mug on the wood block. | mug | 否 | 是 | pick(mug)(Failed because no IK solution exists for the grasping pose; the end configuration is in collision with object  |
| 21 | stkb｜B_covered｜N3 | stkb3_scene0114 | name | Put the golf ball on the wood block. | golf_ball | 否 | 是 | pick(obj1)(Success), place(obj1, table)(Success), pick(golf_ball)(Success), place(golf_ball, wood_block)(Success), pick( |
| 22 | stkb｜B_covered｜N4 | stkb4_scene0333 | support | Put the object on top of the pudding box on the nine hole peg test. | obj1 | 是 | 是 | pick(obj2)(Success), place(obj2, table)(Success), pick(pudding_box)(Failed because obj1 is ontop_of pudding_box), place( |
| 23 | stkb｜B_covered｜N4 | stkb4_scene0208 | name | Put the cups on the wood block. | cups | 否 | 是 | pick(cups)(Success), place(cups, table)(Success), pick(obj2)(Failed because the object is wider than the gripper opening |
| 24 | stkb｜B_covered｜N4 | stkb4_scene0377 | support | Put the object on top of the nine hole peg test on the wood block. | obj1 | 是 | 是 | pick(obj2)(Success), place(obj2, table)(Success), pick(obj1)(Success), place(obj1, wood_block)(Success), pick(obj2)(Succ |
| 25 | stkb｜B_covered｜N4 | stkb4_scene0295 | support | Put the object on top of the nine hole peg test on the pudding box. | obj2 | 否 | 是 | pick(obj2)(Success), place(obj2, table)(Success), pick(obj1)(Success), place(obj1, table)(Success), pick(pudding_box)(Su |
| 26 | stkb｜B_covered｜N4 | stkb4_scene0385 | support | Put the object on top of the nine hole peg test on the tuna fish can. | obj2 | 是 | 是 | （可執行，未達目標） |
| 27 | stkb｜B_covered｜N5 | stkb5_scene0301 | support | Put the object on top of the gelatin box on the master chef can. | obj2 | 是 | 是 | （可執行，未達目標） |
| 28 | stkb｜B_covered｜N5 | stkb5_scene0383 | support | Put the object on top of the gelatin box on the nine hole peg test. | obj2 | 是 | 是 | （可執行，未達目標） |
| 29 | stkb｜B_covered｜N5 | stkb5_scene0353 | direction | Put the object behind the pudding box on the sponge. | obj3 | 否 | 是 | pick(obj2)(Success), place(obj2, table)(Success), pick(obj3)(Success), place(obj3, sponge)(Success), pick(obj2)(Success) |
| 30 | stkb｜B_covered｜N5 | stkb5_scene0288 | support | Put the object on top of the wood block on the master chef can. | obj1 | 是 | 是 | pick(obj2)(Success), place(obj2, table)(Success), pick(obj1)(Success), place(obj1, table)(Success), pick(wood_block)(Suc |
| 31 | stkb｜B_covered｜N6 | stkb6_scene0400 | support | Put the object on top of the pudding box on the wood block. | obj1 | 否 | 是 | pick(obj1)(Failed because no IK solution exists for the grasping pose; the end configuration is in collision with object |
| 32 | stkb｜B_covered｜N6 | stkb6_scene0207 | support | Put the object on top of the nine hole peg test on the sponge. | obj2 | 是 | 是 | （可執行，未達目標） |
| 33 | stkb｜B_covered｜N6 | stkb6_scene0337 | support | Put the object on top of the nine hole peg test on the wood block. | obj1 | 否 | 是 | pick(obj1)(Success), place(obj1, table)(Success), pick(obj2)(Success), place(obj2, table)(Success), pick(wood_block)(Suc |
| 34 | stkb｜B_covered｜N6 | stkb6_scene0140 | conj | Put the object that is to the right of the bowl and behind the sponge on the gelatin box. | obj3 | 是 | 否 | （可執行，未達目標） |
| 35 | stkb｜B_covered｜N6 | stkb6_scene0335 | support | Put the object on top of the master chef can on the pudding box. | obj1 | 是 | 是 | （可執行，未達目標） |
| 36 | stkb｜B_covered｜N6 | stkb6_scene0531 | support | Put the object on top of the gelatin box on the wood block. | obj4 | 是 | 是 | （可執行，未達目標） |
| 37 | stkb｜B_covered｜N6 | stkb6_scene0445 | support | Put the object on top of the nine hole peg test on the gelatin box. | obj3 | 是 | 否 | （可執行，未達目標） |
| 38 | stkb｜B_covered｜N6 | stkb6_scene0544 | support | Put the object on top of the tuna fish can on the nine hole peg test. | obj4 | 否 | 是 | pick(obj3)(Success), place(obj3, table)(Success), pick(obj4)(Success), place(obj4, table)(Success), pick(tuna_fish_can)( |
| 39 | stkb｜B_covered｜N6 | stkb6_scene0558 | support | Put the object on top of the cracker box on the rubiks cube. | obj2 | 是 | 是 | pick(obj2)(Success), place(obj2, table)(Success), pick(obj1)(Success), place(obj1, cracker_box)(Failed because no IK sol |
| 40 | stkb｜A_under_B｜N3 | stkb3_scene0135 | direction | Put the object in front of the cups on the tomato soup can. | obj1 | 是 | 是 | （可執行，未達目標） |
| 41 | stkb｜both_covered｜N5 | stkb5_scene0370 | support | Put the object under the foam brick on the nine hole peg test. | obj2 | 是 | 是 | pick(foam_brick)(Success), place(foam_brick, table)(Success), pick(obj2)(Success), place(obj2, foam_brick)(Success), pic |
| 42 | stkb｜both_covered｜N5 | stkb5_scene0374 | support | Put the object under the foam brick on the nine hole peg test. | obj2 | 是 | 是 | （可執行，未達目標） |
| 43 | stkb｜both_covered｜N6 | stkb6_scene0512 | support | Put the object under the cups on the sponge. | obj4 | 否 | 否 | pick(obj2)(Success), place(obj2, table)(Success), pick(obj1)(Success), place(obj1, table)(Success), pick(obj1)(Success), |
| 44 | stkb｜both_covered｜N6 | stkb6_scene0555 | support | Put the object under the gelatin box on the wood block. | obj1 | 否 | 是 | pick(gelatin_box)(Success), place(gelatin_box, table)(Success), pick(obj1)(Success), place(obj1, wood_block)(Failed beca |
| 45 | stkb｜both_covered｜N6 | stkb6_scene0470 | support | Put the object under the cups on the nine hole peg test. | obj4 | 是 | 是 | （可執行，未達目標） |
| 46 | stkb｜both_covered｜N6 | stkb6_scene0417 | support | Put the object under the potted meat can on the nine hole peg test. | obj1 | 否 | 是 | pick(potted_meat_can)(Success), place(potted_meat_can, table)(Success), pick(obj2)(Success), place(obj2, table)(Success) |

拿過 A：38 題；沒拿過 A（認錯物體）：8 題。

## v2 → v3 換題紀錄

篩題要留下「GT 下參考解可行」的題（TASK_SPEC §6）。540 題參考解在新開的 move_group 上重檢（`rescreen_runs/rescreen540.json`）：539 題與篩題相同，1 題不同。

| 動作 | 場景 | 格 | 名次 | 類型 | 指令 | 依據 |
|---|---|---|---|---|---|---|
| 移除 | nb4_scene0421 | nb｜both_clear｜N4 | 4 | name | Put the rubiks cube on the gelatin box. | rescreen（新開 move_group）geo_place；`rescreen_runs/rescreen540.json`、`recheck_runs/nb4_scene0421_05749e226cc01d73_n5.json`、`diag_runs/nb4_scene0421_05749e226cc01d73_retreat.json` |
| 補上 | nb4_scene0077 | nb｜both_clear｜N4 | 60 | name | Put the tuna fish can on the sponge. | 補篩 `screen_runs_v3/v3run01.json`（新開 move_group）；規劃 答對，1 輪 |

被移除的題：11-16 篩題通過；之後在 3 個各自新開的 move_group 上，參考解都是放置後往上退的直線路徑只走到 90%（geo_place）。
沿退回路徑逐 1 cm 用解析 IK＋碰撞檢查皆可行；退回終點手臂伸直（elbow≈0°）。11-16 為何通過無法重現（當時 move_group 可能已長時間未重啟，狀態不明）。
補篩時 #52–56 因程式錯誤被重篩（結果與原篩題逐題相同，沿用原結果）：5 題。

## 檔案

| 用途 | 檔案 |
|---|---|
| 規劃 | `plan_formal_gg_v2.py`、`plan_formal_gg_v3.py`；log `logs/gg_v2/subset9.log`、`logs/gg_v2/full540.log`、`logs/gg_v3/newtask.log` |
| 重檢／診斷 | `recheck_ref_gg_v2.py`、`replay_screen_order.py`、`rescreen_ref_gg_v2.py`、`diag_retreat_run.py`＋`llm_label/exec/grasp_oracle_formal_diagretreat.py` |
| 換題 | `screen_results_v3.py`、`screen_formal_v3.py`（`screen_runs_v3/v3run01.json`）、`assemble_formal_v3.py` |
| move_group 包裝 | `run_with_move_group.sh`（每次實驗新開、跑完關） |

