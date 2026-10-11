# 執行第 1 階段：位姿 + IK 可達性（stkb3_scene0001「拿起 O0」）— 2026-10-12

指令：`llm_label/exec/stage1_poses_ik.py stkb3_scene0001 0`
輸出：`data/eval/llm_label_exec_stkb3/stkb3_scene0001/O0/stage1_ik.json`（含 build_meta）
計畫來源：`llm_label_plan_stkb3_sayplan_unblk`（pick(O1, view_el30_az135) → place(O1, table) → pick(O0, view_el30_az135) → done）
規格見腳本 docstring（使用者 2026-10-12 確認）。IK 用 Webots toolSlot 鏈數值解（DH 解析鏈與 toolSlot 的相對轉換隨關節角變動，
5 組隨機關節角最大元素差 1.72，已數值確認不可互換）。運動學模組由主線唯讀匯入（arm worktree 的 my_ur_kinematics submodule 為空）。

## 結果
分母：9 個需要手臂位姿的基本動作（open/close 只動夾爪，不計）。可達 = 位置誤差 ≤ 5 mm 且接近軸、閉合軸角度誤差 ≤ 2°。

| 高階步 | 基本動作 | TCP 目標 (m) | 可達 | 位置誤差 | capsule 無碰撞 |
|---|---|---|---|---|---|
| pick(O1) | move_above | (-0.110, 0.447, 0.350) | 是 | 0.0 mm | 是 |
| pick(O1) | descend | (0.480, -0.012, 0.124) | 是 | 0.0 mm | 是 |
| pick(O1) | lift | (-0.110, 0.447, 0.350) | 是 | 0.0 mm | 是 |
| place(O1) | move_above(table) | (0.020, 0.110, 0.350) | 是 | 0.0 mm | 是 |
| place(O1) | descend(table) | (0.020, 0.110, 0.090) | 是 | 0.0 mm | 是 |
| place(O1) | lift | (0.020, 0.110, 0.350) | 是 | 0.0 mm | 是 |
| pick(O0) | move_above | (-0.090, 0.431, 0.350) | 是 | 0.0 mm | 是 |
| pick(O0) | descend | (0.481, -0.012, 0.020) | 是 | 0.3 mm | **否** |
| pick(O0) | lift | (-0.090, 0.431, 0.350) | 是 | 0.0 mm | 是 |

幾何細節：
- pick(O1) 接近方向 (0.755, -0.588, -0.289)：只往下 16.8°；預備點離質心水平 0.747 m。pick(O0) 接近方向 (0.718, -0.558, -0.415)，水平 0.723 m。
- O1 水平 OBB 邊長 0.093 × 0.048 m；O0 0.113 × 0.090 m。
- place 落點 L = (0.02, 0.11)，離其他物體質心最近 0.477 m；放置 TCP z = 0.090 m。
- 相鄰位姿關節最大變化：pick(O1) 預備點→descend 283.1°、descend→lift 283.1°；place 41.0°；pick(O0) 276.2°。

## 事實 / 待決
- 9/9 位姿單點可達。
- pick(O0) descend 未通過 capsule 檢查（is_collision_free：連桿 capsule 自碰撞 + 桌面淨空 0.06 m；此檢查原為相機視角設計，看不到夾爪與相機）。
- 預備點 → descend 關節變化 >270°：兩端 IK 解落在不同分支；「沿 −a 直線下探」需要笛卡兒直線路徑，現有 bridge 只做關節空間規劃。
- el30 視角的接近線幾乎水平（往下 17–25°），預備點離物體 0.72–0.75 m，直線下探會橫越桌面。
- 放置：抓取為傾斜接近、放置為垂直朝下 → 手中物體會被轉動；放置高度假設物體姿態不變（矛盾，待決）。
- D_TCP = 0.176962 m 的參考 frame 未經數值核對【待驗證】。
