# G-G 物理模擬：正式題目 v3（540 題 × 5 輪）

腳本：`llm_label/experiments/task_design_20261115/phys_formal_summary.py`（定義見檔首）。

## 設定

| 項目 | 內容 |
|---|---|
| 題目 | `data/eval/llm_label_tasks_formal_k20_v3/tasks.json`，540 題；規劃（`RESULT_gg_v3.md`）答對 494 題才進物理模擬 |
| 執行 | `phys_formal_rep5.py` → `phys_formal_sync.py --fast --lift-check`（同步步進；流程與參數同 sayplan_nl_20261111/plan_exec_phys_sync.py＋plan_exec_phys.py） |
| Webots | `llm_label/ros2/grasp_webots_launch.py`，每輪新開、跑完關（ROS_DOMAIN_ID 62、無 GUI） |
| 軌跡 | 規劃最後一輪 official 檢查器的 trajectory（開迴路，不重新規劃） |
| 碰撞體 | `sayplan_nl_20261111/collision_select.json`（24 物體），其餘原碰撞體；⚠ 071_nine_hole_peg_test 原碰撞方塊 xy 約實物 1.6 倍（同資料集拍攝與舊物理模擬，未改） |
| 成功判定 | `phys_formal_report.py`＝plan_exec_phys_report.py：completed ∧ A–B 接觸點重合（1 µm）∧ cenz(A)>cenz(B)；init on 須等於場景圖 on（全部通過） |
| 分母 | 一律 540；規劃答錯 46 題每輪記失敗、算 0/5 |

**每輪成功（494 題中）：r0 478、r1 477、r2 479、r3 477、r4 478；以 540 為分母輪均 88.5%。**

## 依組

| 組 | 題數 | 規劃答對 | completed（輪均） | success（輪均） | 每題成功比例平均 | 5/5 | 0/5 | 不穩（1–4/5） |
|---|---|---|---|---|---|---|---|---|
| nb | 80 | 80 | 80.0 | 76.0 | 95.0% | 76 | 4 | 0 |
| occb | 80 | 78 | 78.0 | 77.0 | 96.2% | 77 | 3 | 0 |
| stkb | 380 | 336 | 336.0 | 324.8 | 85.5% | 322 | 52 | 6 |
| **全部** | 540 | 494 | 494.0 | 477.8 | 88.5% | 475 | 59 | 6 |

## 依格（組｜條件｜N）

| 格 | 題數 | 規劃答對 | completed（輪均） | success（輪均） | 每題成功比例平均 | 5/5 | 0/5 | 不穩（1–4/5） | 篩題排除數 |
|---|---|---|---|---|---|---|---|---|---|
| nb｜both_clear｜N3 | 20 | 20 | 20.0 | 20.0 | 100.0% | 20 | 0 | 0 | 20 |
| nb｜both_clear｜N4 | 20 | 20 | 20.0 | 18.0 | 90.0% | 18 | 2 | 0 | 41 |
| nb｜both_clear｜N5 | 20 | 20 | 20.0 | 18.0 | 90.0% | 18 | 2 | 0 | 33 |
| nb｜both_clear｜N6 | 20 | 20 | 20.0 | 20.0 | 100.0% | 20 | 0 | 0 | 17 |
| occb｜both_clear｜N3 | 20 | 20 | 20.0 | 20.0 | 100.0% | 20 | 0 | 0 | 11 |
| occb｜both_clear｜N4 | 20 | 20 | 20.0 | 19.0 | 95.0% | 19 | 1 | 0 | 34 |
| occb｜both_clear｜N5 | 20 | 19 | 19.0 | 19.0 | 95.0% | 19 | 1 | 0 | 48 |
| occb｜both_clear｜N6 | 20 | 19 | 19.0 | 19.0 | 95.0% | 19 | 1 | 0 | 56 |
| stkb｜A_covered｜N3 | 20 | 20 | 20.0 | 20.0 | 100.0% | 20 | 0 | 0 | 11 |
| stkb｜A_covered｜N4 | 20 | 18 | 18.0 | 18.0 | 90.0% | 18 | 2 | 0 | 11 |
| stkb｜A_covered｜N5 | 20 | 20 | 20.0 | 20.0 | 100.0% | 20 | 0 | 0 | 11 |
| stkb｜A_covered｜N6 | 20 | 17 | 17.0 | 15.0 | 75.0% | 15 | 5 | 0 | 19 |
| stkb｜A_under_B｜N3 | 20 | 19 | 19.0 | 19.0 | 95.0% | 19 | 1 | 0 | 1 |
| stkb｜A_under_B｜N4 | 20 | 20 | 20.0 | 19.8 | 99.0% | 19 | 0 | 1 | 0 |
| stkb｜A_under_B｜N5 | 20 | 20 | 20.0 | 18.4 | 92.0% | 18 | 1 | 1 | 1 |
| stkb｜A_under_B｜N6 | 20 | 20 | 20.0 | 16.6 | 83.0% | 16 | 2 | 2 | 0 |
| stkb｜B_covered｜N3 | 20 | 18 | 18.0 | 18.0 | 90.0% | 18 | 2 | 0 | 4 |
| stkb｜B_covered｜N4 | 20 | 15 | 15.0 | 14.8 | 74.0% | 14 | 5 | 1 | 10 |
| stkb｜B_covered｜N5 | 20 | 16 | 16.0 | 15.0 | 75.0% | 15 | 5 | 0 | 9 |
| stkb｜B_covered｜N6 | 20 | 11 | 11.0 | 11.0 | 55.0% | 11 | 9 | 0 | 7 |
| stkb｜both_clear｜N3 | 20 | 20 | 20.0 | 20.0 | 100.0% | 20 | 0 | 0 | 25 |
| stkb｜both_clear｜N4 | 20 | 18 | 18.0 | 17.0 | 85.0% | 17 | 3 | 0 | 12 |
| stkb｜both_clear｜N5 | 20 | 17 | 17.0 | 17.0 | 85.0% | 17 | 3 | 0 | 11 |
| stkb｜both_clear｜N6 | 20 | 13 | 13.0 | 13.0 | 65.0% | 13 | 7 | 0 | 16 |
| stkb｜both_covered｜N4 | 20 | 20 | 20.0 | 20.0 | 100.0% | 20 | 0 | 0 | 14 |
| stkb｜both_covered｜N5 | 20 | 18 | 18.0 | 18.0 | 90.0% | 18 | 2 | 0 | 7 |
| stkb｜both_covered｜N6 | 20 | 16 | 16.0 | 14.2 | 71.0% | 14 | 5 | 1 | 12 |

## 依描述類型

| 類型 | 題數 | 規劃答對 | completed（輪均） | success（輪均） | 每題成功比例平均 | 5/5 | 0/5 | 不穩（1–4/5） |
|---|---|---|---|---|---|---|---|---|
| name | 259 | 256 | 256.0 | 245.6 | 94.8% | 245 | 12 | 2 |
| support | 111 | 76 | 76.0 | 74.2 | 66.8% | 74 | 36 | 1 |
| direction | 130 | 124 | 124.0 | 121.0 | 93.1% | 119 | 8 | 3 |
| conj | 20 | 18 | 18.0 | 17.0 | 85.0% | 17 | 3 | 0 |
| neg | 20 | 20 | 20.0 | 20.0 | 100.0% | 20 | 0 | 0 |

## 規劃答對但物理沒有 5/5 的 19 題

失敗原因欄＝各失敗輪的判定（未完成:<stop>／無A–B接觸／A不在B上）與輪數；只列事實，不推原因。

| # | 格 | 場景 | 類型 | A → B | 計畫步數 | 成功輪數 | completed 輪數 | 失敗原因（輪數） |
|---|---|---|---|---|---|---|---|---|
| 1 | nb｜both_clear｜N4 | nb4_scene0223 | name | 055_baseball → 026_sponge | 2 | 0/5 | 5/5 | 無A–B接觸×5 |
| 2 | nb｜both_clear｜N4 | nb4_scene0223 | name | 055_baseball → 010_potted_meat_can | 2 | 0/5 | 5/5 | 無A–B接觸＋A不在B上×5 |
| 3 | nb｜both_clear｜N5 | nb5_scene0154 | conj | 009_gelatin_box → 036_wood_block | 2 | 0/5 | 5/5 | 無A–B接觸＋A不在B上×5 |
| 4 | nb｜both_clear｜N5 | nb5_scene0121 | name | 012_strawberry → 010_potted_meat_can | 2 | 0/5 | 5/5 | 無A–B接觸＋A不在B上×5 |
| 5 | occb｜both_clear｜N4 | occb4_scene0069 | direction | 054_softball → 026_sponge | 2 | 0/5 | 5/5 | 無A–B接觸×5 |
| 6 | stkb｜A_covered｜N6 | stkb6_scene0409 | name | 009_gelatin_box → 036_wood_block | 4 | 0/5 | 5/5 | 無A–B接觸＋A不在B上×5 |
| 7 | stkb｜A_covered｜N6 | stkb6_scene0366 | name | 002_master_chef_can → 036_wood_block | 4 | 0/5 | 5/5 | 無A–B接觸＋A不在B上×5 |
| 8 | stkb｜A_under_B｜N5 | stkb5_scene0321 | name | 009_gelatin_box → 061_foam_brick | 4 | 0/5 | 5/5 | 無A–B接觸＋A不在B上×5 |
| 9 | stkb｜A_under_B｜N6 | stkb6_scene0487 | name | 007_tuna_fish_can → 005_tomato_soup_can | 4 | 0/5 | 5/5 | 無A–B接觸＋A不在B上×5 |
| 10 | stkb｜A_under_B｜N6 | stkb6_scene0513 | direction | 002_master_chef_can → 061_foam_brick | 4 | 0/5 | 5/5 | 無A–B接觸×5 |
| 11 | stkb｜B_covered｜N5 | stkb5_scene0280 | name | 021_bleach_cleanser → 036_wood_block | 4 | 0/5 | 5/5 | 無A–B接觸＋A不在B上×5 |
| 12 | stkb｜both_clear｜N4 | stkb4_scene0122 | name | 058_golf_ball → 010_potted_meat_can | 2 | 0/5 | 5/5 | 無A–B接觸＋A不在B上×5 |
| 13 | stkb｜both_covered｜N6 | stkb6_scene0227 | support | 008_pudding_box → 003_cracker_box | 6 | 0/5 | 5/5 | 無A–B接觸＋A不在B上×5 |
| 14 | stkb｜A_under_B｜N6 | stkb6_scene0510 | name | 026_sponge → 061_foam_brick | 4 | 1/5 | 5/5 | 無A–B接觸×1、無A–B接觸＋A不在B上×3 |
| 15 | stkb｜both_covered｜N6 | stkb6_scene0467 | support | 009_gelatin_box → 071_nine_hole_peg_test | 6 | 1/5 | 5/5 | 無A–B接觸×4 |
| 16 | stkb｜A_under_B｜N5 | stkb5_scene0287 | name | 008_pudding_box → 009_gelatin_box | 4 | 2/5 | 5/5 | 無A–B接觸×2、無A–B接觸＋A不在B上×1 |
| 17 | stkb｜A_under_B｜N6 | stkb6_scene0494 | direction | 008_pudding_box → 077_rubiks_cube | 4 | 2/5 | 5/5 | 無A–B接觸×2、無A–B接觸＋A不在B上×1 |
| 18 | stkb｜A_under_B｜N4 | stkb4_scene0363 | direction | 009_gelatin_box → 005_tomato_soup_can | 4 | 4/5 | 5/5 | 無A–B接觸＋A不在B上×1 |
| 19 | stkb｜B_covered｜N4 | stkb4_scene0169 | direction | 021_bleach_cleanser → 002_master_chef_can | 4 | 4/5 | 5/5 | 無A–B接觸×1 |

## 檔案

| 用途 | 檔案 |
|---|---|
| 每輪原始紀錄 | `phys_formal_runs/full_r{0..4}.json` |
| 每輪判定 | `phys_formal_runs/full_r{0..4}_report.json` |
| log | `phys_formal_runs/logs/full_r{0..4}_{launch,stdout}.log` |
| 小子集（6 題 1 輪，全成功） | `phys_formal_runs/subset6_r0*.json` |

