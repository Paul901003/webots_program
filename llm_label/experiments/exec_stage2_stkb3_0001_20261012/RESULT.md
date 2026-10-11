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
