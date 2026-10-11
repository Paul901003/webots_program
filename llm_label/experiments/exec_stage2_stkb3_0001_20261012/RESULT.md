# 執行第 2 階段：MoveIt 規劃（stkb3_scene0001「拿起 O0」）— 2026-10-12

指令：`ros2 launch ur5e_2f140_planning planning_bridge_launch.py`（主線 ros2_ws，只啟動未修改）後，
`llm_label/exec/stage2_moveit.py stkb3_scene0001 0 --only 1`（先檢查 T1）→ `data/eval/llm_label_exec_stkb3/stkb3_scene0001/O0/stage2_moveit.json`

## 結果
- T1（home → pick(O1) 預備點）：失敗，`MoveIt error code: 99999`，61.2 s。
- 診斷（只印，未存）：
  - 同起訖不放任何碰撞物、只放 O0 / O1 / O2：全部 99999 → 與場景物體無關。
  - 對照：home → 已知拍攝視角（scene_manifest viewpoints[0]）規劃成功（26 waypoints）→ bridge 正常。
  - `llm_label/exec/diag_check_validity.py`（MoveIt /check_state_validity，group ur5e_arm）：home 與 3 個拍攝視角 valid=True；
    第 1 階段的 6 個位姿（3 個預備點 + 3 個下探末端）全部 valid=False，接觸對（各列前 6 個）：

| 位姿 | 接觸對（MoveIt 模型） |
|---|---|
| pick(O1) 預備點 | forearm_link↔右指(inner_finger/pad/knuckle/outer_finger)、wrist_1_link↔左指 |
| pick(O1) 下探末端 | forearm_link↔左右 knuckle / 右 outer_finger / robotiq_140_base_link、左 inner_knuckle↔wrist_1_link |
| place(O1) 預備點 | upper_arm_link↔左右手指各部 |
| place(O1) 下探末端 | upper_arm_link↔左右手指、robotiq_140_base_link |
| pick(O0) 預備點 | camera_link↔wrist_1_link、forearm_link↔左指各部 |
| pick(O0) 下探末端 | wrist_1_link↔camera_link、forearm_link↔左 outer_finger、右手指↔table_link（深 0.018–0.044 m） |

## 事實
- 第 1 階段的 IK 只檢查 capsule（看不到夾爪與相機），選出的解在 MoveIt 模型中夾爪與前臂/上臂自碰撞。
- pick(O0)（pudding box 質心 z = 0.020 m）沿傾斜方向下探到質心時，夾爪手指穿入桌面。
- 診斷時第一次用了錯誤的 group 名（ur_manipulator），回報了 home 也碰撞的錯誤結果；改用 SRDF 的 ur5e_arm 後 home 為 valid。

---

# 第 1 階段第三版（stage1c_moveit.py：IK 候選交 MoveIt 檢查 + 夾取點上抬）— 2026-10-12

使用者決定：(1) IK 候選逐一交 MoveIt /check_state_validity（含夾爪/相機/桌面/場景物體），直線每段也檢查；
(2a) 夾取點 g = 質心 + (0,0,δ)，δ 每 5 mm 上抬，取最小能全通過者。
指令：`llm_label/exec/stage1c_moveit.py stkb3_scene0001 0` → `.../O0/stage1c.json`；檢查服務 `llm_label/exec/moveit_validity_server.py`。

## 結果
- pick(O1, view_el30_az135)：δ = 0～0.080 m 共 17 個全部失敗（δ ≤ 0.060 每個 2 組 IK 解、δ ≥ 0.065 無 IK 解）；
  被拒 26 個候選全部在「預備點」就碰撞（前臂↔手指、相機↔wrist_1）。all_ok = false，MoveIt 檢查 26 次。
- 執行中發現：REMOVE 不存在的碰撞物 id 會使 ApplyPlanningScene 失敗 → 檢查服務改為記錄已加入的 id、只移除存在者（已修正）。

## 診斷（只印，未存）：O1 各視角預備點（δ=0）— 200 個隨機種子 × 兩閉合軸正負號，不放場景物體
| 視角 | 接近方向 | IK 解數 | MoveIt 無碰撞解數 |
|---|---|---|---|
| view_el30_az135 | (0.76, -0.59, -0.29) | 2 | 0 |
| view_el30_az195 | (0.94, 0.19, -0.28) | 2 | 0 |
| view_el30_az210 | (0.88, 0.38, -0.29) | 2 | 0 |
| view_el30_az240 | (0.62, 0.72, -0.31) | 2 | 1 |
| view_el45_az135 | (0.69, -0.51, -0.51) | 0 | 0 |
| view_el45_az225 | (0.70, 0.48, -0.52) | 2 | 1 |
| view_el60_az180 | (0.72, -0.02, -0.70) | 2 | 1 |
| view_el60_az195 | (0.70, 0.11, -0.70) | 2 | 1 |
| view_el60_az255 | (0.37, 0.53, -0.77) | 2 | 1 |
| view_el75_az105 | (0.31, -0.31, -0.90) | 2 | 0 |
| view_el75_az225 | (0.43, 0.19, -0.88) | 2 | 1 |
| view_el90 | (0.24, -0.02, -0.97) | 2 | 0 |

- 事實：200 種子下每個預備點最多 2 組 IK 解（關節極限內）；O1 在 6/12 視角有無碰撞的預備點解，LLaVA 選的 view_el30_az135 不在其中。
- 只檢查了預備點，尚未檢查這 6 個視角的下探直線與 δ。
