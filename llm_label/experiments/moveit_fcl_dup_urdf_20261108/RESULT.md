# MoveIt FCL 假自碰撞的根因：URDF 重複 world→base_link（2026-11-07～08）

起因：使用者要求「從頭到尾都不能用近似網格」。現行流程用 Bullet（會把網格轉凸包），FCL 用原始網格但 2026-10-21 起回報「前臂/wrist_1 ↔ 手指」假自碰撞（`moveit_collision_diag_20261021/RESULT.md` §2，當時原因未知）。
本次全部為只讀診斷；repo 新增檔：`llm_label/moveit/ur5e_2f140_camfix_nodup.urdf.xacro`、`llm_label/moveit/planning_camfix_nodup_launch.py`（舊檔不動）。
基準 commit 328190b；MoveIt `ros-jazzy-moveit-core 2.12.4`、系統 `libfcl 0.7.0`、python-fcl 0.7.0.11（webots_visual_hull 環境）。診斷腳本複製在 `scripts/`（原在暫存目錄，路徑常數需依環境調整）。
被測姿態：`data/eval/llm_label_geo_stkb3/stkb3_scene0001/rejected_poses_check.json` 的 7 個（`scripts/poses7.txt`）＋ 5 個對照（同 10-21）。

## 1. 根因（已證實）
- `ur5e_2f140_camfix.urdf.xacro` 第 12–17 行自寫 `world_joint`（world→base_link），第 19–28 行又以 `parent="world"` 呼叫 `ur_robot`；`ur_macro.xacro` 第 271 行再建 `base_joint`（parent→base_link）。主線 `ros2_ws/src/ur5e_2f140_planning/urdf/ur5e_2f140.urdf.xacro` 第 11–28 行相同寫法。
- xacro 輸出的 URDF 每個 link 只出現一次（27 個），但 MoveIt `RobotModel`（`scripts/mvtest`，直接連結 moveit_core 2.12.4）載入後：

| 項目 | 原 URDF | 刪 world_joint（nodup） |
|---|---|---|
| link 總數 | 52 | 27 |
| 帶碰撞幾何 link | 39（base_link 以下 19 個各 2 份；table_link 1 份） | 20 |
| joint 數 / 變數數 | 52 / 24 | 27 / 12 |

- 兩份副本中一份的關節變數永遠是預設 0 → 幽靈手臂停在全 0° 姿態。姿態 O0_short_th90_h+1_k+1_ik0 下：
  幽靈 forearm (0.425, 0, 0.1625)、幽靈 right_inner_finger (0.912, 0.364, 0.063)；真 forearm (0.383, −0.064, 0.336)、真 right_inner_finger (0.836, 0.071, 0.190)。
  UR5e 全 0° 時手臂沿 +x 水平伸直、高 z≈0.16，穿過真夾爪位置 → FCL 回報「forearm ↔ 手指」＝幽靈前臂 ↔ 真手指。
- 排除的其他解釋（逐項實測）：

| 檢查 | 結果 |
|---|---|
| python-fcl：MoveIt FK 位姿＋URDF 碰撞 STL（原始/凸包；布林與 contact 模式） | 前臂/wrist_1 ↔ 夾爪 0 對相交，最短距離 63.0–63.9 mm（10 姿態）；對照「夾爪壓桌」測到指墊↔桌面（檢查有效） |
| 系統 libfcl 0.7.0 C++（OBBRSS BVH、contact 模式，同 MoveIt） | 8 對（forearm/wrist_1 × 4 夾爪連桿）全不碰撞，forearm↔right_inner_finger 距離 0.237 m |
| move_group 參數 padding / scale | 無（domain 58、59 皆無） |
| MoveIt 內部載入的網格範圍 | forearm 世界 z 0.278–0.461、right_inner_finger z 0.146–0.196（不重疊） |
| MoveIt 自建 FCL 幾何直接 `fcl::collide` | 3 對皆不碰撞 |
| 照 MoveIt 流程 DynamicAABBTree 自碰撞 | 重現碰撞；命中的是第二個 forearm 物件（不同 geometry 指標），名稱（userData）與實際 link 一致 → 不是名稱錯置 |
- 反事實（`scripts/mvtest`，同一程式、FCL）：

| 姿態 | 原 URDF | nodup |
|---|---|---|
| O0_short_th90_h+1_k+1_ik0 | 碰撞 7：forearm↔right_inner_finger/pad/knuckle/outer_finger、wrist_1↔right 手指 | 無 |
| O0_short_th90_h+1_k-1_ik0 | 碰撞 7：forearm↔left 手指…、wrist_1↔left 手指 | 無 |
| O0_long_th90_h+1_k+1_ik0 | 碰撞 4：forearm↔right_inner_finger/pad/knuckle/outer_finger | 無 |
| O0_long_th90_h+1_k-1_ik0 | 碰撞 4：forearm↔left 同上 | 無 |
| O1_long_th75_h+1_k-1_ik0 | 無 | 無 |
| O1_long_th45_h+1_k+1_ik0 | 碰撞 4：forearm↔right_inner_finger/pad、wrist_1↔right_inner_finger… | 無 |
| O1_long_th45_h+1_k-1_ik0 | 碰撞 4：同上 left | 無 |
| 對照：夾爪壓桌 [-10,-40,60,-110,-90,0] | 碰撞 14（前 3 筆 forearm↔指節，幽靈） | 碰撞 2：left/right_inner_finger_pad↔table_link |
| 對照：手肘 170 [0,-90,170,-90,-90,0] | 碰撞 7：camera↔table、forearm↔shoulder、robotiq_base↔upper_arm… | 同 |
| 對照：手肘 -170 [0,-90,-170,-90,-90,0] | 碰撞 4：forearm↔shoulder、shoulder↔wrist_1、upper_arm↔wrist_1… | 同 |
| 對照：應 valid [0,-60,100,-170,0,0] | 無 | 無 |
（HOME 列批次檔漏跑；move_group 測試見 §2 有 HOME。）

## 2. nodup URDF 在 move_group（FCL，domain 59，`planning_camfix_nodup_launch.py`，collision_detector 未設＝FCL）重測
(a) `/check_state_validity`（`llm_label/exec/diag_check_validity.py`）：

| 姿態 | 結果 |
|---|---|
| 7 個被拒姿態 | 全部 valid |
| 夾爪壓桌 | invalid：table_link↔left/right_inner_finger_pad |
| 手肘 170 | invalid：camera↔table、shoulder↔forearm、robotiq_base↔upper_arm、shoulder↔wrist_1、upper_arm↔wrist_1/2 |
| 手肘 -170 | invalid：forearm↔shoulder、wrist_1↔shoulder、wrist_1↔upper_arm、wrist_2↔upper_arm |
| 應 valid | valid |
| HOME | valid |

(b) 半徑 5 mm 小球（場景物體網格）放在原 FCL 接觸點，姿態 O0_short_th90_h+1_k+1_ik0（`scripts/probe_contact.py`）：

| 小球位置 | 碰到小球的連桿 | 其他接觸 |
|---|---|---|
| (0.84, 0.06, 0.192) | right_inner_finger、right_inner_knuckle、right_outer_finger | 無（原 URDF：forearm↔手指 4 筆） |
| (0.839, 0.043, 0.132) | right_inner_finger_pad | 無 |
| (0.844, 0.082, 0.193) | right_inner_finger、right_outer_finger | 無 |
| (0.383, −0.064, 0.336)（前臂 link 原點，網格內部） | 無（valid） | 無 |

(c) 凸包測試（`scripts/bowl_test.py`）：stkb4_scene0003 的 024_bowl 平移 (−0.03, −0.08, 0) m，HOME。python-fcl：原始網格不相交、凸包相交（left_inner_finger、pad）。
nodup FCL：**valid、無接觸**（原始網格）。對照（11-07，舊 URDF）：Bullet invalid（left_inner_finger/pad↔BOWL）；舊 URDF FCL 無碗接觸但另報 shoulder_link↔shoulder_link、upper_arm_link↔upper_arm_link（幽靈副本）。

(d) FCL 網格為空心表面（`scripts/pad_inside.py`，HOME，網格盒子與左指墊同姿態同中心）：

| 盒子 | valid | 與盒子接觸的連桿 |
|---|---|---|
| 略大於指墊 0.034×0.074×0.0115 m（指墊整片在內） | False | left_inner_finger、left_inner_knuckle（**指墊本身未回報**） |
| 0.06×0.12×0.06 m | False | left_inner_finger、left_inner_knuckle、left_outer_finger |
| 小於指墊、穿過指墊 0.02×0.05×0.02 m | False | left_inner_finger、left_inner_finger_pad |
另（b）前臂內部小球未回報。→ 完全包在網格內、不穿過任何三角面的部分不算碰撞；上列情況整體仍因相鄰連桿穿過表面而判碰撞。

## 3. Bullet 會把網格轉凸包（已證實）與影響量
- 原始碼（moveit2 jazzy `collision_env_bullet.cpp` addToManager 與 link 建構、`bullet_utils.cpp` createShapePrimitive「Create a convex hull shape to approximate Trimesh」）：world 物體與機器人 link 的 MESH 一律 CONVEX_HULL；附著物體 USE_SHAPE_TYPE（原始三角網格）。
- 實測：§2(c) 的碗位置 Bullet 判碰撞、原始網格不相交。
- 凸包多出厚度（凸包表面 4000 點到原始網格表面距離；`scripts/hull_gap.py`；55 場 54 種物體各取首見場景；網格非封閉故無體積比）：

| 物體 | 取自場景 | p95 (mm) | 最大 (mm) |
|---|---|---|---|
| 052_extra_large_clamp | stkb3_scene0014 | 38.0 | 59.9 |
| 024_bowl | stkb4_scene0003 | 43.1 | 52.2 |
| 051_large_clamp | stkb4_scene0001 | 27.0 | 45.1 |
| 065-j_cups | stkb3_scene0014 | 19.3 | 42.0 |
| 065-i_cups | stkb4_scene0005 | 18.8 | 39.4 |
| 025_mug | stkb3_scene0010 | 16.9 | 38.2 |
| 065-h_cups | stkb3_scene0012 | 16.4 | 36.0 |
| 065-g_cups | stkb3_scene0007 | 15.3 | 35.4 |
| 065-f_cups | stkb3_scene0012 | 15.3 | 33.4 |
| 011_banana | stkb3_scene0010 | 26.2 | 33.1 |
| 033_spatula | stkb4_scene0004 | 25.2 | 31.0 |
| 065-e_cups | stkb3_scene0002 | 12.7 | 29.2 |
| 065-d_cups | stkb5_scene0191 | 12.1 | 27.9 |
| 050_medium_clamp | stkb5_scene0002 | 17.0 | 26.7 |
| 065-c_cups | stkb3_scene0004 | 10.5 | 25.9 |
| 029_plate | stkb4_scene0003 | 23.9 | 25.1 |
| 065-b_cups | stkb4_scene0001 | 9.1 | 24.3 |
| 065-a_cups | stkb3_scene0001 | 9.2 | 21.9 |
| 071_nine_hole_peg_test | stkb3_scene0006 | 11.1 | 21.4 |
| 019_pitcher_base | stkb3_scene0003 | 14.3 | 20.6 |
| 042_adjustable_wrench | stkb3_scene0004 | 13.2 | 19.3 |
| 038_padlock | stkb3_scene0003 | 9.1 | 16.2 |
| 031_spoon | stkb5_scene0190 | 13.1 | 15.2 |
| 044_flat_screwdriver | stkb6_scene0005 | 8.6 | 9.9 |
| 043_phillips_screwdriver | stkb4_scene0004 | 8.5 | 9.7 |
| 030_fork | stkb3_scene0006 | 6.8 | 9.2 |
| 006_mustard_bottle | stkb3_scene0007 | 5.8 | 8.8 |
| 021_bleach_cleanser | stkb3_scene0013 | 4.6 | 8.5 |
| 003_cracker_box | stkb3_scene0015 | 5.8 | 8.1 |
| 013_apple | stkb5_scene0005 | 1.5 | 7.8 |
| 032_knife | stkb5_scene0001 | 5.7 | 7.5 |
| 005_tomato_soup_can | stkb3_scene0018 | 5.1 | 6.3 |
| 061_foam_brick | stkb3_scene0009 | 0.8 | 6.0 |
| 015_peach | stkb3_scene0008 | 0.6 | 5.5 |
| 010_potted_meat_can | stkb4_scene0200 | 4.4 | 5.3 |
| 007_tuna_fish_can | stkb3_scene0005 | 4.1 | 4.3 |
| 040_large_marker | stkb4_scene0005 | 1.6 | 4.3 |
| 002_master_chef_can | stkb3_scene0003 | 3.7 | 4.2 |
| 016_pear | stkb4_scene0002 | 2.6 | 4.0 |
| 026_sponge | stkb3_scene0011 | 1.8 | 3.6 |
| 018_plum | stkb6_scene0005 | 0.7 | 3.2 |
| 077_rubiks_cube | stkb3_scene0002 | 0.8 | 2.4 |
| 008_pudding_box | stkb3_scene0001 | 1.3 | 2.3 |
| 004_sugar_box | stkb3_scene0001 | 1.6 | 2.2 |
| 009_gelatin_box | stkb3_scene0006 | 0.9 | 2.1 |
| 017_orange | stkb5_scene0005 | 0.1 | 2.0 |
| 012_strawberry | stkb6_scene0175 | 0.7 | 1.9 |
| 053_mini_soccer_ball | stkb3_scene0009 | 0.6 | 1.6 |
| 014_lemon | stkb5_scene0003 | 0.4 | 1.4 |
| 036_wood_block | stkb3_scene0008 | 0.7 | 1.3 |
| 054_softball | stkb3_scene0020 | 0.5 | 0.9 |
| 055_baseball | stkb5_scene0003 | 0.3 | 0.8 |
| 056_tennis_ball | stkb6_scene0004 | 0.3 | 0.6 |
| 057_racquetball | stkb5_scene0189 | 0.1 | 0.2 |
機器人 17 個 mesh 連桿：手臂 7 個 0.0 mm、夾爪零件最大 0.2 mm、camera_link 最大 0.7 mm（碰撞網格本身已是凸的）。
對 g12 正式結果實際改變幾題：**未量（待驗證）**。

## 4. 同期驗證：D_TCP 與開爪指墊位置（`scripts/verify_tcp.py`，4 姿態）
程式 TCP＝Webots toolSlot + D_TCP(0.176962)·y；實際＝MoveIt FK 兩指墊 link 原點中點（URDF 指墊碰撞方塊 origin 為 0）。

| 夾爪角 | 指墊中點−程式TCP 沿接近軸 | 沿閉合軸 | 其他 | 兩指墊中心距離/2 | 淨寬 |
|---|---|---|---|---|---|
| 0（全開） | −0.13～+0.39 mm | +0.20～+0.70 mm | 0.10～0.57 mm | 68.02 mm | 128.53 mm |
| 0.3 rad | +15.56～+16.08 mm | +0.20～+0.70 mm | 0.10～0.57 mm | 42.58 mm | 77.66 mm |
→ 全開時 D_TCP 正確（<1 mm）；OPEN_HALF 0.07 近似差約 2 mm（實際 68.02 mm）；合爪時指墊沿接近軸前移（0.3 rad 約 16 mm），其他合爪角未量。

## 5. 影響與未決
- 先前所有 MoveIt 結果（Bullet＋camfix URDF）的模型都含重複副本。Bullet 依 link 名稱管理碰撞物件（同名合併），已測姿態下用的是真副本；**其餘連桿/姿態是否都用真副本未逐一驗證（待驗證）**。
- 主線 ros2_ws 的 xacro 有同樣問題（只讀，未改）。
- 是否整條流程改用 FCL＋nodup URDF：待使用者決定。

## 6. 切換後首次即時展示（2026-11-08，commit 93209a2，FCL＋nodup，domain 59）
`ROS_DOMAIN_ID=59 llm_label/exec/live_demo.py stkb3_scene0004 0 --no-webots --no-rviz`
- 規劃：兩輪 LLM 計畫與 Bullet 時相同（r1 pick(O0) 符號違規；r2 pick(O1)→place(O1,table)→pick(O0)→done 通過）。
- 執行：pick(O1) 5 段、place(O1) 4 段全部通過；pick(O0) 選到 short θ=75° h_sign=+1、合爪角 0.176 rad（Bullet 下為 θ=60°），
  RRT（36 點）、下探（10 點）、合爪通過，**直線抬起 fraction 0.909 失敗**，執行停止。
- oracle（grasp_llm3，同規則）判此夾法抬起通過，即時執行（RRT 從目前姿態出發）卻失敗；**原因未查（待驗證）**。

## 7. pick(O0) θ75 抬起失敗的原因：預備點在手肘奇異點（2026-11-08，FCL＋nodup，domain 59）
腳本：`scripts/diag_lift.py`、`scripts/diag_lift75.py`（攔截 grasp_llm3 抬起的 cartesian 請求，就地查停點）、`scripts/ik_probe.py`（/compute_ik）。
場景狀態同 §6（pick(O1)→place(O1,table) 之後），候選 short θ=75° h_sign=+1。
- oracle 選哪個候選會變：§6 即時執行時 oracle 選 θ75；本節第一次重跑 oracle 選 θ60（θ90 兩個 IK 解 prep_no_ik、θ75 h+1 兩解 cartesian_lift 0.909、θ75 h−1 prep_no_ik、θ60 ok）。
- 停點不是碰撞：停點 valid、無接觸；往上 2/5/10 mm（Webots IK）皆 valid、無接觸。
- 抬起路徑關節（O0 θ75，兩個 IK 解）：elbow 30.5° → 9.4° / 8.6°，Jacobian（MoveIt FK 數值差分）最小奇異值 0.0852 → 0.0267 / 0.0245；
  對照 O1 θ60 抬起成功：elbow 30.9° → 6.7°，最小奇異值 0.0861 → 0.0189（更接近奇異仍成功）→ 「離奇異多近」單獨不能解釋成敗。
- θ75 重跑 10 次（eval_cand）：**10/10 失敗**；17 次抬起全部 fraction 0.9091（另 3 次第二解下探 fraction 0）；停點距預備點 5.1–9.1 mm。
- /compute_ik（種子＝停點）：+2 mm、+5 mm 17/17 有解（avoid_collisions 開/關、timeout 0.05/1 s 皆是）；
  預備點（+10 mm＝目標）所有解 **elbow ∈ [−0.59°, +0.59°]**；timeout 0.05 s（＝kinematics.yaml）34 次中 7 次 −31（NO_IK_SOLUTION），timeout 1 s 34 次 0 次失敗；
  同一點出現 elbow ±8.8° 兩支解（手肘上/下翻）。
- 結論：θ75 的預備點（夾取點沿 −u 退 0.10 m）落在手肘完全伸直（elbow≈0°）＝工作空間邊緣的奇異點；直線抬起最後一段要穿過奇異點，MoveIt 笛卡兒路徑停在 0.909。
  與碰撞、FCL/nodup 無關。成敗具隨機性（本節 10/10 失敗；前一輪 1 次成功；§6 時 oracle 那次成功）。
- 未確認：MoveIt cartesian 在停點因哪個檢查停下（+2/+5 mm 皆有 IK 解，非單純 IK 失敗）——待讀 cartesian_interpolator 原始碼。
- 另：抬起起點 FCL 回報 O0（附著）↔ table_link 深度 0、invalid，而 ACM 已允許該對——未查。

## 8. MoveIt 笛卡兒路徑在停點停下的條件（讀 moveit2 2.12.4 原始碼）
- `cartesian_path_service_capability.cpp` 第 186–188 行：`computeCartesianPath(..., MaxEEFStep(max_step), CartesianPrecision{}, constraint_fn)`（jump_threshold 0＝disabled）。
- `cartesian_interpolator.cpp` 第 206–272 行：steps＝floor(距離/max_step)+1（抬起 ≈0.10 m／0.01 → 11 步）；每步 `setFromIK(..., timeout 0.0 → kinematics.yaml 0.05 s, 種子＝上一步)`，
  再 `validateAndImproveInterval`（第 62–109 行）：上一步與這一步關節中點的 FK 須與笛卡兒中點差 ≤ 1 mm／0.01 rad（`CartesianPrecision` 預設，hpp 第 48–53 行），
  否則二分並對中點再求 IK，最細到 max_resolution 1e-5；**任一步 IK 失敗或二分到底仍不合格即停**，回傳最後成功步的比例。
- 對照 §7：fraction 0.9091＝10/11＝每次都在第 11 步（預備點）失敗。種子＝停點時預備點的 KDL 結果有三類：0.05 s 內無解（7/34）、
  關節繞一圈（例 shoulder_pan 358.14° 對 −1.86°、wrist_2 255.37° 對 −104.63°）、手肘上下翻（elbow ±8.8°）；後兩類使關節中點偏離直線，二分無法修正。
  每次停下由哪一類觸發未逐次記錄。
- 意義：oracle 檢查與執行各自重新規劃，同一夾法結果可能不同（§6 即 oracle 通過、執行失敗）。

## 9. 附著物 ↔ table_link 的 ACM 遺失（2026-11-08，FCL＋nodup，domain 59）
腳本：`scripts/read_acm.py`（/get_planning_scene 讀 ACM）、`acm_attached.py`、`acm_repro.py`、`acm_var.py`、`acm_race.py`、`acm_race2.py`。
- 最小案例正常：HOME、tool0 附著 O0 方塊插入桌面 5 mm；預設 ACM → invalid（O0↔table_link 0.005）；ACM+(O0,table_link) → valid，讀回兩向 True。
- 重建 §7 抬起起點：S.scene(全部)→acm()→attached→S.scene([],[O0])→acm([(O0,table_link)]) → 讀回 ACM **無 O0**（24 項）；check：附著 O0 時 invalid（O0↔table_link 深度 0；O0 網格最低 z=0＝桌面頂），不附著 valid。
- 條件測試（acm_var）：world 空 / O1 / O1,O2 / O2 時 extra (O0,table) 都寫入；**O0 曾為場景物體後移除** → 寫不進。
- 時序（每格 3 次；值＝設 ACM 後立即讀 / 1.5 s 後讀）：
  - 移除後等 0、0.05、0.2、0.5、1.0、2.0 s 再設 ACM（加入後已等 1.5 s）：18/18 含 O0。
  - 加入後等 0、0.05、0.1、0.2 s 再移除＋設 ACM：12/12 **無 O0**；等 0.5、1.5 s：6/6 含 O0。
- 結論（數據）：物體加入後約 ≤0.2 s 內被移除，之後為它設的 ACM 項目遺失；≥0.5 s 正常。
- 原始碼（2.12.4）：PlanningSceneMonitor 發布時 scene_＝parent_scene_->diff()（psm.cpp 388–389），發布執行緒非同步 pushDiffs→clearDiffs（517–518）；
  pushDiffs 先複製子場景 ACM，再對 world_diff 中 DESTROY 且非場景附著物者 removeEntry（planning_scene.cpp 361–380）。
  **未解釋**：為何間隔 ≥0.5 s 不刪、為何「立即讀」已無 O0——待驗證。
- 影響（待驗證，未量）：grasp_llm3.try_ik 每個 IK 解結束時把目標加回、下一個解再移除，間隔可能 <0.5 s → 目標↔桌面/支撐物的 ACM 遺失 → 抬起被誤判碰撞。g12 正式結果（Bullet）用同一 PlanningSceneMonitor，可能同受影響。

## 10. ACM 遺失的機制與修正：改用正規附著（2026-11-08，FCL＋nodup，domain 59）
腳本：`scripts/acm_verify_test.py`、`acm_loss_time.py`、`v2_tests.py`；讀 ACM 用 `llm_label/exec/acm_reader.py`（常駐，免每次重開行程）。
### 10.1 「設完 ACM 立刻讀回」無效（已刪 faithful_acm_verified.py）
同情境（加入 O0→立即移除→設 ACM(O0,table_link)；附著物插入桌面 5 mm）：

| 版本 | 加入→移除 | n | 立即 check valid | 立即讀有 O0 | 1.5 s 後讀有 O0 | 1.5 s 後 check valid | 重試 |
|---|---|---|---|---|---|---|---|
| 原版 | 0 s | 12 | 12/12 | 12/12 | 0/12 | 0/12 | — |
| 原版 | 0.5 s | 6 | 6/6 | 6/6 | 6/6 | 6/6 | — |
| 立即讀回版 | 0 s | 12 | 12/12 | 12/12 | 0/12 | 0/12 | 全 0 |
| 立即讀回版 | 0.5 s | 6 | 6/6 | 6/6 | 6/6 | 6/6 | 全 0 |

規則設完當下在，之後才被刪，立即讀回永遠通過。§9「立即讀已無 O0」可能是當時每次讀都新開 read_acm.py 行程、啟動 >0.26 s（待驗證，未量）。
### 10.2 消失時間（acm_loss_time，每 ~0.05 s 讀一次、3 s，8 次）
8/8 在設 ACM 後 0.256–0.258 s（加入後 0.262–0.265 s）消失，之後不再出現。
### 10.3 機制（讀 MoveIt 2.12.4 原始碼；與 §9、§10.2 數據一致；合併時間點未在 move_group 內直接記錄）
- 我們的指令先寫進草稿場景 scene_；發布執行緒（psm.cpp 463–541）在有變更時 pushDiffs 合併進 parent 再 clearDiffs，之後 `rate.sleep()`；
  頻率 `publish_planning_scene_hz` 預設 4.0（psm.cpp 264；/move_group 未覆寫）→ 合併間隔 0.25 s。執行緒閒置時收到變更立即合併。
- 草稿的 world_diff 每物體只記最後動作（world_diff.cpp notify：DESTROY 覆蓋）。pushDiffs（planning_scene.cpp 361–380）先複製草稿 ACM，
  再對 DESTROY 且「場景狀態未附著」的物體 removeEntry。
- 快（加入後立刻移除）：加入→立即合併→休息 0.25 s；移除＋設 ACM 累積在草稿 → 下次合併先複製 ACM、再因 DESTROY 刪 O0 條目。
  慢（≥0.5 s）：移除時執行緒閒置→立即合併（刪舊條目）→之後才設 ACM，草稿已無 DESTROY → 保留。
- 根因：faithful server 夾起＝「scene REMOVE＋每次請求 robot_state 臨時附上」，MoveIt 場景狀態不知道物體被夾，只看到刪除。
### 10.4 官方做法（MoveIt Task Constructor ros2 分支 demo/src/pick_place_task.cpp 240–310、335–412；demo/config/panda_config.yaml）
pick：允許(手,物)→合爪→attachObject（processAttachedCollisionObjectMsg：取場景同名物體、移出場景、附著）→允許(物,支撐面)→抬起 1–10 cm→禁止(物,支撐面)。
place：放置位姿高於桌面 place_surface_offset 0.0001 m→下放→開爪→禁止(手,物)→detachObject→退回。
另讀：setPlanningSceneDiffMsg 先 setCurrentState（先設關節再處理附著）再 ACM 再 world；conversions.cpp 389–390 is_diff=False 會清附著物；
/joint_state_publisher 持續發全 0（實測），故 attach/detach 必須在同一 diff 帶 q。
### 10.5 新檔：moveit_faithful_server_v2.py、faithful_v2.py、live_demo_v2.py（舊檔不改）
v2：attach/detach 指令（同一 diff 帶 q＋finger）；check/fk/plan/cartesian 狀態 is_diff=True、不收 attached；get_world/get_attached 讀回。
### 10.6 驗證（v2_tests.py）

| # | 測什麼 | n | 結果 |
|---|---|---|---|
| T1 | attach 後附著物頂點（link→world）vs 原網格 | 12 | 最大誤差 0（四捨五入 1e-9 m） |
| T2 | 加入後立刻 attach＋ACM(O0,table)，設後 0/0.5/1.5/3 s：ACM 有 O0↔table_link、抬起起點 valid | 12 | 每個時間點 12/12、12/12 |
| T3 | 3 s 後仍附著 tool0、場景無 O0 | 12 | 12/12 |
| T4 | HOME 插桌 5 mm：不加 ACM / 加 ACM / shoulder_lift −100° 不加 ACM | 1 | invalid（O0↔table_link 0.005）/ valid / valid |
| T5 | detach（pan 10°）後場景 O0 vs 預期 | 1 | 最大誤差 0 |
| T6 | 附著物底面 z=0.1 mm / 0.0 mm，不加 ACM | 1 | valid / invalid（O3↔table_link 0.0） |
| T7 | stkb3_scene0004 場景、無附著物，v2 vs 舊版（poses7 7＋隨機 50） | 57 | valid 相同 57/57、接觸清單相同 57/57（舊版 invalid 40） |
| T8 | `ROS_DOMAIN_ID=59 live_demo_v2.py stkb3_scene0004 0 --no-webots`（log：scripts/t8_live_demo_v2.txt） | 1 | 見下 |

T8 逐段：LLM 計畫通過 → pick(O1)：RRT 41 點、下探 9 點、attach O1＋ACM(O1↔table_link、O1↔O0)、抬起 9 點、取消允許 → place(O1, table)：平移 [-0.18,-0.34,-0.14]（z 已加 0.1 mm）、RRT 34 點、下放 6 點、detach、抬起 6 點 →
pick(O0)：夾法 short θ75 h+1、RRT 36 點、下探 10 點、attach O0＋ACM(O0↔table_link)、**抬起 fraction 0.9091 失敗**。
- 抬起起點有通過（fraction>0；若起點 O0↔桌面被判碰撞會是 0），O1 整段 pick→place 也通過。
- 0.9091 與 §6/§7 同一夾法、同一數字；§7 診斷為手肘奇異點。本次未重跑診斷，「同因」為待驗證假設。
