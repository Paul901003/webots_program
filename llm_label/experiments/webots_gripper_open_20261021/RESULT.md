# Webots Robotiq 2F-140 張開受限（2026-10-21）

起因：`traj_O1_v2_bullet_acm` 在 Webots 下探時推倒糖盒（使用者目視）；`traj_O1_v2_bullet_acm_probe.json`（llm_label_traj_probe）
顯示下令張開（0.0）後手指感測值停在 ≈0.317，下探第 3–8 段手臂停住、手指被外推至 0.27–0.28，第 9 段糖盒倒（z 0.127→0.038）。

## 量測（controllers/llm_label_gripper_test，無物體；每姿態：停 1 s → 合起 3 s → 張開 3 s，取各階段最後一筆）

gap = 左 pad 局部 z 軸上兩 pad 中心距 − 0.0075（pad 厚）。

| world | 姿態 | 移到位（張開指令）finger / gap | 合起 finger / gap | 再張開 finger / gap |
|---|---|---|---|---|
| llm_label_gripper_test.wbt（selfCollision TRUE） | home | 0.3169, 0.3170 / 0.0749 | 0.700, 0.700 / 0.0006 | 0.3168, 0.3169 / 0.0749 |
| 同上 | O1_prep | 0.3169, 0.3172 / 0.0749 | 0.700, 0.700 / 0.0006 | 0.3168, 0.3168 / 0.0749 |
| 同上 | O2_prep | 0.3165, 0.3165 / 0.0750 | 0.700, 0.700 / 0.0006 | 0.3169, 0.3168 / 0.0749 |
| llm_label_gripper_test_noselfcol.wbt（selfCollision FALSE） | home | 0.0, 0.0 / 0.1285 | 0.700, 0.700 / 0.0006 | 0.0, 0.0 / 0.1285 |
| 同上 | O1_prep | 0.0, 0.0 / 0.1285 | 0.700, 0.700 / 0.0006 | 0.0, 0.0 / 0.1285 |
| 同上 | O2_prep | 0.0, 0.0 / 0.1285 | 0.700, 0.700 / 0.0006 | 0.0, 0.0 / 0.1285 |

資料：`data/eval/llm_label_geo_stkb3/stkb3_scene0001/gripper_open_test_v2.json`、`gripper_open_test_noselfcol.json`
（`gripper_open_test.json` 為第一版，指墊未找到、gap 為 null，只有 finger 值）。

## 結論（數據支持）

- UR5e `selfCollision TRUE` 時夾爪張開停在 0.317 rad（淨寬 0.0749 m），與姿態無關；改 FALSE 即可張到 0（淨寬 0.1285 m）。
  → 張開受限與 Webots 機器人自碰撞有關。哪兩個零件互擋**未量測**。
- Webots 實測淨寬與 URDF 換算一致：0 rad 0.1285（URDF 0.1285）、0.317 rad 0.0749（URDF 0.0745）。
- grasp_gen 的 `open_half 0.07`（近似）對應淨寬約 0.1325；實測張開時兩 pad 中心距 0.136 → open_half 實測 0.068。
- 糖盒（寬 0.093）、布丁盒（0.090）> 0.0749 → 在 selfCollision TRUE 下夾不進；杯子（0.057）可。
