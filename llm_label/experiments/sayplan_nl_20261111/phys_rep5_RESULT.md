# 341 題 × 5 輪重跑（同步版）結果

⚠ 題目設計不夠嚴謹，暫時驗證。

## 來源
- 執行：`phys_rep5_run.py`（使用者 2026-11-15「好」）。每輪重開 Webots（`llm_label/ros2/grasp_webots_launch.py`），跑 `plan_exec_phys_sync.py --fast --lift-check --traj-src recheck_qwen_round_official_full358.json`，輸出為 `plan_exec_phys_round_official_sync_r{0..4}.json`。
- 判定：`plan_exec_phys_report.py`，輸出為 `..._r{k}_report.json`。成功規則是 completed ∧ A–B 接觸點重合(1µm) ∧ cenz(A)>cenz(B)，和原本那次相同，由腳本 assert 檢查。
- 對照：`plan_exec_phys_round_official_report.json`，是原本非同步版只跑一次的結果。
- 彙整：`phys_rep5_summary.py`，完整輸出在 `phys_rep5_summary.out`。

## 結果
| 輪 | 題數 | 執行完 | 成功 |
|---|---|---|---|
| 原本（非同步，1 次） | 341 | 337 | 325 |
| 同步 r0 | 341 | 339 | 327 |
| 同步 r1 | 341 | 338 | 325 |
| 同步 r2 | 341 | 339 | 325 |
| 同步 r3 | 341 | 338 | 327 |
| 同步 r4 | 341 | 339 | 326 |

| 5 次中成功次數 | 題數 |
|---|---|
| 5/5 | 319 |
| 4/5 | 4 |
| 3/5 | 2 |
| 2/5 | 4 |
| 1/5 | 5 |
| 0/5 | 7 |

穩定成功(5/5) 319；穩定失敗(0/5) 7；不穩(1–4/5) 15
每題成功比例平均 0.9560（= 1630/1705）

非 5/5 的題（全部列出）：
| 場景#題 | A → B | 同步 5 次成功 | 同步 5 次執行完 | 各輪成功 r0..r4 | 各輪停止原因 r0..r4 | 原本執行完 | 原本成功 | 原本 stop |
|---|---|---|---|---|---|---|---|---|
| stkb3_scene0030#1 | 017_orange → 007_tuna_fish_can | 0/5 | 5/5 | XXXXX | None / None / None / None / None | 是 | 是 | None |
| stkb4_scene0288#0 | 009_gelatin_box → 077_rubiks_cube | 4/5 | 5/5 | OOOOX | None / None / None / None / None | 是 | 是 | None |
| stkb4_scene0310#0 | 036_wood_block → 002_master_chef_can | 0/5 | 5/5 | XXXXX | None / None / None / None / None | 是 | 否 | None |
| stkb4_scene0310#2 | 036_wood_block → 002_master_chef_can | 1/5 | 5/5 | XXXOX | None / None / None / None / None | 是 | 否 | None |
| stkb4_scene0363#0 | 009_gelatin_box → 005_tomato_soup_can | 4/5 | 5/5 | OOXOO | None / None / None / None / None | 是 | 否 | None |
| stkb4_scene0364#2 | 038_padlock → 003_cracker_box | 3/5 | 5/5 | XXOOO | None / None / None / None / None | 是 | 否 | None |
| stkb5_scene0059#1 | 014_lemon → 005_tomato_soup_can | 4/5 | 5/5 | OOOOX | None / None / None / None / None | 是 | 是 | None |
| stkb5_scene0164#1 | 054_softball → 026_sponge | 0/5 | 5/5 | XXXXX | None / None / None / None / None | 是 | 否 | None |
| stkb5_scene0164#2 | 054_softball → 026_sponge | 1/5 | 5/5 | OXXXX | None / None / None / None / None | 是 | 否 | None |
| stkb5_scene0280#0 | 021_bleach_cleanser → 036_wood_block | 0/5 | 5/5 | XXXXX | None / None / None / None / None | 是 | 否 | None |
| stkb5_scene0287#0 | 008_pudding_box → 009_gelatin_box | 2/5 | 5/5 | OXXOX | None / None / None / None / None | 是 | 是 | None |
| stkb5_scene0332#0 | 002_master_chef_can → 008_pudding_box | 1/5 | 1/5 | XXXXO | lift_fail / lift_fail / lift_fail / lift_fail / None | 是 | 是 | None |
| stkb5_scene0332#1 | 002_master_chef_can → 008_pudding_box | 2/5 | 2/5 | OOXXX | None / None / lift_fail / lift_fail / lift_fail | 是 | 是 | None |
| stkb5_scene0332#2 | 002_master_chef_can → 008_pudding_box | 2/5 | 2/5 | XXOOX | lift_fail / lift_fail / None / None / lift_fail | 否 | 否 | lift_fail |
| stkb6_scene0231#0 | 038_padlock → 005_tomato_soup_can | 4/5 | 5/5 | OOOXO | None / None / None / None / None | 是 | 否 | None |
| stkb6_scene0231#2 | 038_padlock → 005_tomato_soup_can | 2/5 | 5/5 | XOXOX | None / None / None / None / None | 是 | 否 | None |
| stkb6_scene0239#1 | 012_strawberry → 002_master_chef_can | 3/5 | 3/5 | OXOXO | None / lift_fail / None / lift_fail / None | 是 | 是 | None |
| stkb6_scene0245#0 | 030_fork → 009_gelatin_box | 1/5 | 5/5 | XXXXO | None / None / None / None / None | 否 | 否 | lift_fail |
| stkb6_scene0245#2 | 030_fork → 009_gelatin_box | 1/5 | 5/5 | XXXXO | None / None / None / None / None | 否 | 否 | lift_fail |
| stkb6_scene0330#0 | 002_master_chef_can → 007_tuna_fish_can | 0/5 | 5/5 | XXXXX | None / None / None / None / None | 是 | 否 | None |
| stkb6_scene0409#1 | 009_gelatin_box → 036_wood_block | 0/5 | 5/5 | XXXXX | None / None / None / None / None | 是 | 否 | None |
| stkb6_scene0496#0 | 008_pudding_box → 009_gelatin_box | 0/5 | 5/5 | XXXXX | None / None / None / None / None | 是 | 是 | None |

原本失敗但同步 5/5 成功：2 題 ['stkb5_scene0235#2', 'stkb6_scene0239#0']

## 重現方式

### 環境
環境版本記錄在 `phys_rep5_manifest.json` 的 `env` 欄位：
- Webots R2025a
- ROS 2 Jazzy：webots-ros2-driver 2025.0.0、ros2-control/controller-manager 4.44.0、moveit 2.12.4
- 物理腳本用 Python 3.12.3（/usr/bin/python3.12）；判定腳本用 webots_visual_hull 環境的 Python 3.10.10

### 不在 git 裡的輸入
這些輸入都在 symlink 到 /home/cho/webots_program 的 `data/` 與 `urdfs/`，共 995 檔，逐檔 sha256 記在 `phys_rep5_manifest.json` 的 `inputs`：
- `data/eval/llm_label_plan_sp_p1_qwen14b_v3_remote/<scene>/plans.json`：Qwen 計畫
- `data/labels/stkb/<n>/<scene>/actual/annotations.json`：初始場景
- `data/eval/llm_label_sg_stkb_world/<scene>/scene_graph.json`
- `urdfs/ycb_assets/<obj>/**` 與 `<obj>.urdf`：56 個物體

數量為 163 場、341 題。

### 執行鏈（程式都在 git）

**1. 軌跡來源 `recheck_qwen_round_official_full358.json`**
- 由 `recheck_qwen_round_official.py` 產生。
- 用到的程式：
  - `llm_label/plan_check_g17s_fast_round_official.py`
  - `exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_round_official.py`
  - `exec/faithful_v5_round.py`
  - `exec/moveit_faithful_server_v5_round.py`
  - `exec/prep_d_round.py`
  - `exec/ik_ur5e_official.py`
- 前置：先啟動 move_group，用 `llm_label/moveit/planning_camfix_nodup_validate_lvsf_totg_launch.py`（LLM_LVSF=3.6e-4、LLM_TOTG_PATH_TOL=0.01）。
- 參數記在該 json 的 `build_meta`。

**2. 物理模擬（每輪）**
- 指令：`./phys_rep5_run.py`。
- 每輪的步驟：
  1. 啟動 `llm_label/ros2/grasp_webots_launch.py`。它使用：
     - 世界 `worlds/llm_label_grasp_ros2.wbt`
     - supervisor `controllers/llm_label_grasp_sup/llm_label_grasp_sup.py`
     - `llm_label/ros2/controllers.yaml`
     - `llm_label/ros2/ur5e_2f140_webots.urdf`
  2. 執行 `./plan_exec_phys_sync.py --fast --lift-check --traj-src recheck_qwen_round_official_full358.json --out plan_exec_phys_round_official_sync_r{k}.json`。它 import `plan_exec_phys.py` 與 `grasp_phys_ros2.py`，讀 `collision_select.json` 與 `scene_settle_check.json`。
  3. 執行 `plan_exec_phys_report.py`，它 import `srp/stage3_graph/gt_relations.py`。
- 環境：`ROS_DOMAIN_ID=62`、`WEBOTS_GUI=0`。
- 執行紀錄：`phys_rep5_logs/r{k}_stdout.log`、`r{k}_launch.log`、`phys_rep5_run.log`。
- `r0_stdout_permdenied.log` 是第一次啟動因執行檔沒有執行權限而失敗的紀錄，那次沒有產生任何結果。

**3. 彙整**：`./phys_rep5_summary.py > phys_rep5_summary.out`。

### 已驗證可重現的部分（2026-11-15）
- **判定報告**：把 5 輪原始輸出 `r{k}.json` 複製到 scratch，重跑 `plan_exec_phys_report.py`，5 份 `_report.json` 和本資料夾的逐位元相同。
- **彙整**：重跑 `phys_rep5_summary.py`，輸出和 `phys_rep5_summary.out` 逐位元相同。

### 無法逐位元重現的部分
物理模擬本身每次重跑結果不同，本實驗就顯示了這一點：15 題 5 次中有成功也有失敗。所以重新執行步驟 2，只能期望得到同分布的結果，不會得到同一份 json。

步驟 1 的 RRT 規劃也有隨機性，這部分沒有重跑驗證過。
