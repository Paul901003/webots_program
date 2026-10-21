# MoveIt 碰撞檢查診斷（2026-10-21）

起因：grasp_gen（stkb3_scene0001）預備點姿態被 MoveIt `/check_state_validity` 拒絕，回報「前臂/wrist_1 ↔ 手指」「相機 ↔ wrist_1」。
被檢查的 7 個姿態：`data/eval/llm_label_geo_stkb3/stkb3_scene0001/rejected_poses_check.json`（diag_export_rejected_poses.py 產生）。
場景中無物體（只看機器人本身）。

## 1. 相機碰撞網格掛載錯誤（已修正）

- 主線 URDF `camera_mount`（xyz 0 -0.10 -0.03、rpy 1.570796 -1.570796 0）＝ Webots D455 節點相對 tool0 的位姿（旋轉矩陣最大差 4e-6、位置 ≤1 mm，4 個姿態對照）。
- 但碰撞 STL 是 Webots 外觀 `IntelRealsenseD455.dae` 的原始座標（外框差 <0.5 mm），Webots proto 內另有 `Solid translation 0.013 0 0、rotation (1,1,1) 120°`；主線 URDF 沒有套用這一層 → 網格長邊（0.125 m）變成垂直、少 13 mm。
- 修正：`llm_label/moveit/ur5e_2f140_camfix.urdf.xacro`（只改 camera_mount 為 xyz 0 -0.10 -0.017、rpy 0 0 π），launch `llm_label/moveit/planning_camfix_launch.py`。
  驗證：STL 換到 Webots D455 節點座標的範圍（4 姿態）約 ±0.013 × ±0.063 × ±0.015 m，Webots boundingObject ±0.0135 × ±0.0615 × ±0.0125 m。
- 修正後 7 姿態中相機 ↔ wrist_1 的 3 筆全部消失；O1_long_th75_h+1_k-1_ik0 變 valid。

## 2. FCL 回報「前臂/wrist_1 ↔ 手指」

| 檢查 | 結果 |
|---|---|
| STL 擺上 MoveIt FK 位姿（姿態 #3 O0_long_th90_h+1_k+1_ik0） | 前臂網格最低 z 0.278；手指 z 0.12–0.20；無重疊 |
| 只轉 wrist_3（13 個角度） | 接觸點落在較靠近底座那根手指上；相差 180° 的兩角度左右互換、座標相同 |
| 小球探測 MoveIt（FCL）世界碰撞，2299 格點、半徑 1 cm | 13 個零件命中格點與 STL 預期**完全相同**（只 MoveIt 命中 = 0）；前臂命中 z 0.36–0.46 |
| 換 Bullet 碰撞偵測（`LLM_COLLISION_DETECTOR=Bullet`）檢查同 7 姿態 | **7/7 valid**（FCL：6/7 invalid） |

FCL 與 Bullet 對照組（明顯真碰撞）：

| 姿態（joint_deg） | FCL | Bullet |
|---|---|---|
| 夾爪壓進桌面 [-10,-40,60,-110,-90,0] | invalid：前臂 ↔ 夾爪各部（前 6 筆） | invalid：指墊 ↔ 桌面 |
| 手肘對折 170 [0,-90,170,-90,-90,0] | invalid：shoulder↔forearm、upper_arm↔wrist_1/2 等 | invalid：同樣的零件對 |
| 手肘對折 -170 [0,-90,-170,-90,-90,0] | invalid：同上類 | invalid：同上類 |
| [0,-60,100,-170,0,0] | valid | valid |

小球探測一條線（x 0.70–0.90、y 0、z 0.10–0.47，209 點）FCL vs Bullet：命中零件相同 160 點；FCL 有命中 38、Bullet 有命中 66。
差異集中在網格內部（Bullet 命中、FCL 不命中）與部分表面點（FCL 命中、Bullet 不命中，如 x 0.72 z 0.42–0.46 wrist_1）。

**數據支持的結論（範圍：上列姿態）**：零件幾何在 MoveIt 中正確；FCL 的「前臂 ↔ 手指」自碰撞回報在幾何上不成立，Bullet 不回報、但 Bullet 對真實自碰撞與桌面碰撞有偵測。
**未知**：FCL 為何產生此回報；Bullet 為何對部分表面點不命中（待驗證假設：Bullet 對網格的處理方式不同於 FCL，例如凸包或接觸邊界設定——未查證）。

資料：`data/eval/llm_label_geo_stkb3/stkb3_scene0001/moveit_probe_O0_long_th90_k+1_camfix_r010.json`（FCL 全格點）。工具：`llm_label/exec/diag_rviz_moveit_state.py`、`diag_probe_moveit_geometry.py`、`diag_check_validity.py`。

## 3. 改用 Bullet（使用者決定）與「桌面 ↔ 場景物體」ACM

- `grasp_cands_v2_bullet.json`（Bullet、未設 ACM）：**不可使用**。Bullet 把「場景物體外框底面貼桌面（深度 0）」判為碰撞，
  任何有其他物體的場景都 invalid，blockers 被這些接觸污染（O0←O1,O2；O1←O0,O2；O2←O0）。FCL 不把深度 0 算碰撞。
- ACM 驗證（domain 58 Bullet move_group）：
  - `is_diff` 只送 `[table_link, X]` 兩條目 → ACM 被整份取代（22 名稱／45 零件對 → 2 名稱／1 對），home 立刻報相鄰零件自撞。必須讀出整份再改。
  - 整份原樣送回：SRDF 48 組中 3 組「零件對自己」（upper_arm、base_link_inertia、shoulder_link）消失，其餘 45 組零件對保留（不影響碰撞判定）。
  - `moveit_validity_server.py` 新選項 `LLM_ALLOW_TABLE_OBJECTS=1`：場景 {O1,O2} → ACM 47 對（45 + table↔O1、table↔O2）；
    改場景 {O0,O1} → O2 條目移除、table↔O0/O1。三姿態：home valid；手肘對折 170 invalid（自撞照抓）；O0_short_th90_k+1 invalid（只回報 knuckle ↔ O1）。
- `grasp_cands_v2_bullet_acm.json`（Bullet + camfix URDF + ACM；MoveIt 檢查 83 次）：

| 物體 | 結果 | 選中候選 | 被拒（前面的候選） |
|---|---|---|---|
| O0 008_pudding_box | 有可行 | short θ=45 h+1，夾取點 (0.481, −0.012, 0.045) | short θ90/75/60 h+1：inner_knuckle ↔ O1（預備點或下探段）；θ75/60 h−1：無 IK |
| O1 004_sugar_box | 有可行 | long θ=75 h+1，夾取點 (0.466, −0.012, 0.176) | short 全部 7 個、long θ90：無 IK |
| O2 065-a_cups | 有可行 | short θ=90 h+1，夾取點 (0.395, −0.200, 0.042) | （第一個即通過） |

  注意：場景圖 `on`：O1 在 O0 上。O0 的夾取在幾何／碰撞上可行，但物理上 O1 壓在上面——這由規劃層的 `on` 前置條件處理，grasp_gen 不檢查。
  FCL 版（`grasp_cands_v2.json`）：O0、O1 無可行，O2 可行。兩版差了 URDF（camfix）、偵測器（Bullet）、ACM 三項；FCL 版被拒姿態中含第 1、2 節的回報，但**逐筆對照未做**，不把差異全歸因於此。

## 4. MoveIt 規劃完整夾取路徑（plan_grasp_moveit.py，Bullet + camfix + ACM，domain 58）

| 物體 | home→預備點（plan_kinematic_path） | 下探（compute_cartesian_path） | 抬起 | 下探終點 vs grasp_gen 關節最大差 |
|---|---|---|---|---|
| O2 065-a_cups | ok，37 點，終點 vs q_prep 0.056° | ok，fraction 1.000，7 點 | ok，1.000，7 點 | 0.006° |
| O1 004_sugar_box | ok，23 點 | ok，1.000，6 點 | ok，1.000，6 點 | 0.004° |
| O0 008_pudding_box | ok，31 點 | ok，1.000，7 點 | ok，1.000，7 點 | 0.012° |

O2 直線檢查（tool0 FK）：下探總長 0.1000 m、各點偏離直線最大 3e-5 m；相鄰點距離 0.0004–0.0346 m（MoveIt 回傳點不等距；
Webots 逐點以關節空間移動，點間是否仍為直線**未檢查**）；相鄰點關節最大跳動 4.23°。
場景：home→預備點含目標物；下探/抬起不含目標物、未附著（限制同 grasp_gen）。
Webots 軌跡：`traj_moveit_<Oi>_v2_bullet_acm.json`（export_plan_traj.py）。
