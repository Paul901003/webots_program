# RESULT — Webots＋ROS2 物理夾取測試（2026-11-11 ～ 11-13）

目的：找出哪些 YCB 物體在 Webots 物理模擬中真的夾得起來，供後續「規劃任務的物理模擬」使用。
本檔數字全部由同資料夾 JSON 產生（`grasp_phys_final.json`、`grasp_phys_merged.json`、`grasp_collision_cmp.json`、`grasp_contact_diag.json`）。

## 1. 設定

| 項目 | 值 | 來源 |
|---|---|---|
| 模擬 | Webots R2025a、ROS2 Jazzy、`llm_label/ros2/grasp_webots_launch.py`（WEBOTS_GUI=0 最小化、realtime） | launch |
| 世界 | `worlds/llm_label_grasp_ros2.wbt`；夾爪 `protos/llm_label/Robotiq2f140GripperF.proto` | |
| 控制 | 手臂、夾爪皆經 ROS2 JointTrajectoryController；物體由 `controllers/llm_label_grasp_sup`（extern，TCP 5578）生成/讀位姿/接觸點 | |
| 軌跡 | `grasp_traj_export.json`：MoveIt 規劃（rrt→cartesian 下探→gripper→cartesian 抬起），執行時時間 ×3（我們的選擇） | grasp_traj_export.py |
| 物體 | 59 種 YCB 單獨放在 (0.35, 0, 0)，yaw 0/45/90/135；幾何檢查（graspable_objects.json）4 yaw 全可夾 48 種、全不可夾 11 種（無部分可夾） | graspable_objects.py |
| 判定 | detect_grip：手指停住且力矩到上限→object/empty，否則 timeout；非 object 不抬起。成功＝抬起後 z 增加 ≥ 5 cm | grasp_phys_ros2.py |
| 接觸點距離 | 合爪後夾爪所有接觸點（世界座標）轉到物體網格座標，取到 google_16k 網格表面距離 \|signed_distance\|（網格不封閉故取絕對值） | grasp_final_report.py |

**未測（幾何就不可夾，11 種）**：019_pitcher_base、024_bowl、029_plate、035_power_drill、042_adjustable_wrench、048_hammer、051_large_clamp、052_extra_large_clamp、053_mini_soccer_ball、059_chain、071_nine_hole_peg_test。

## 2. 碰撞體修正經過

1. 原碰撞體（`ycb_supervisor_four_view_multi._make_vrml`：網格**軸對齊**外框 Box/Cylinder/Sphere）：192 筆成功 160（`grasp_phys_ros2.json`）。
   `grasp_contact_diag.json`：pudding_box 合爪時夾爪接觸點在碰撞 Box 頂面，碰撞 Box 13.8×12.9 cm，實物最小外接矩形 11.3×9.0 cm → 原因是網格在自身座標斜放、軸對齊框過大（已用接觸點證實）。
   ⚠ 拍攝資料集也用同一函式生成物體，對資料集的影響**未檢查（待驗證假設）**。
2. 直接用網格當碰撞體（`grasp_collision_cmp.json`，pudding_box yaw 0，FAST 模式）：

| 碰撞體 | 速度（倍） | 結果 |
|---|---|---|
| 原 Box | 約 16 | 判定 object 但手指停在 −0.01（卡在 Box 頂），抬升 0 |
| 原始網格 16k 面 | 約 16 | 物體穿過桌面，dz −70 m |
| 簡化網格 1000 面 | 約 16 | 手指 0.217/0.202（規劃 0.201），之後物體飛走 dz +3695 m |

   → 網格碰撞不穩定，不採用。原因（ODE trimesh 接觸或不封閉網格慣量）為**待驗證假設**。
3. 單一貼合旋轉 Box（`collision_obb.py`→`collision_obb.json`，24 物體：SHAPE_TABLE 的 Box 物體＋長寬比 ≥1.1 的 Cylinder 物體；1.1 為我定的門檻）：96 筆成功 89（`grasp_phys_ros2_obb.json`）。不規則物體接觸點距離中位 9–31 mm（夾到碰撞框多出的空間）。
4. 多 Box（`collision_mbox.py`，V-HACD K=8＋每塊 3D 旋轉 Box；K=8 無文獻依據）。
5. 每物體選碰撞體（`collision_select.py`，使用者選 1）：「碰撞體外表面到網格最大距離」較小者 → obb 9 物體、mbox 15 物體；只看幾何、不看夾取結果。
6. 其餘 24 物體（球、圓柱）維持原碰撞體，重跑補記接觸點（`grasp_phys_ros2_orig_contacts.json`）。

## 3. 最終結果（`grasp_phys_final.json`，48 物體 × 4 yaw＝192 筆）

| 碰撞體 | 物體數 | 筆數 | 改前成功 | 最終成功 |
|---|---|---|---|---|
| obb | 9 | 36 | 31 | 34 |
| mbox | 15 | 60 | 33 | 53 |
| orig | 24 | 96 | 96 | 96 |
| 合計 | 48 | 192 | 160 | 183 |

單一 Box 跑法（grasp_phys_ros2_obb.json 24 物體 96 筆）成功 89 ；其中 mbox 15 物體 55 /60

「改前」＝原碰撞體（grasp_phys_ros2.json）。mbox 15 物體在單一 Box 時成功 55/60，換多 Box 後 53/60。

### 3.1 每物體

| 物體 | 最終碰撞體 | 改前成功 | 單一 Box 成功 | 最終成功 | 最終失敗 yaw（判定） | 最終距離中位 mm（yaw 0/45/90/135） | 最終距離最大 mm | 單一 Box 距離中位 mm（yaw 0/45/90/135） |
|---|---|---|---|---|---|---|---|---|
| 002_master_chef_can | orig | 4/4 | — | 4/4 | — | 0.7 / 0.7 / 0.7 / 0.7 | 1.5 | — |
| 003_cracker_box | obb | 4/4 | 4/4 | 4/4 | — | 6.4 / 8.6 / 4.2 / 4.0 | 9.4 | 6.4 / 8.6 / 4.2 / 4.0 |
| 004_sugar_box | obb | 4/4 | 4/4 | 4/4 | — | 2.4 / 2.5 / 2.4 / 2.5 | 9.0 | 2.4 / 2.5 / 2.4 / 2.5 |
| 005_tomato_soup_can | orig | 4/4 | — | 4/4 | — | 0.9 / 0.9 / 0.9 / 0.9 | 3.6 | — |
| 006_mustard_bottle | obb | 4/4 | 4/4 | 4/4 | — | 9.2 / 9.2 / 11.8 / 9.2 | 22.9 | 9.2 / 9.2 / 11.8 / 9.2 |
| 007_tuna_fish_can | orig | 4/4 | — | 4/4 | — | 0.9 / 0.9 / 0.9 / 1.0 | 1.1 | — |
| 008_pudding_box | obb | 0/4 | 4/4 | 4/4 | — | 2.0 / 2.1 / 1.9 / 2.1 | 4.8 | 2.0 / 2.1 / 1.9 / 2.1 |
| 009_gelatin_box | obb | 4/4 | 4/4 | 4/4 | — | 1.5 / 1.5 / 1.5 / 1.5 | 3.1 | 1.5 / 1.5 / 1.5 / 1.5 |
| 010_potted_meat_can | mbox | 4/4 | 4/4 | 4/4 | — | 2.9 / 3.2 / 2.9 / 3.4 | 3.6 | 1.5 / 1.5 / 1.4 / 1.4 |
| 011_banana | mbox | 0/4 | 4/4 | 4/4 | — | 8.7 / 7.3 / 8.7 / 7.4 | 12.1 | 19.3 / 19.3 / 19.5 / 19.3 |
| 012_strawberry | orig | 4/4 | — | 4/4 | — | 1.5 / 1.4 / 1.5 / 1.4 | 2.5 | — |
| 013_apple | orig | 4/4 | — | 4/4 | — | 0.8 / 0.8 / 0.8 / 0.8 | 1.1 | — |
| 014_lemon | orig | 4/4 | — | 4/4 | — | 0.2 / 0.3 / 0.2 / 0.3 | 0.6 | — |
| 015_peach | orig | 4/4 | — | 4/4 | — | 2.3 / 2.3 / 2.3 / 2.3 | 3.5 | — |
| 016_pear | mbox | 4/4 | 4/4 | 4/4 | — | 12.3 / 12.4 / 13.4 / 12.8 | 21.3 | 13.5 / 12.4 / 13.5 / 12.4 |
| 017_orange | orig | 4/4 | — | 4/4 | — | 0.4 / 0.4 / 0.4 / 0.4 | 0.7 | — |
| 018_plum | orig | 4/4 | — | 4/4 | — | 1.3 / 1.1 / 1.3 / 1.1 | 2.3 | — |
| 021_bleach_cleanser | mbox | 4/4 | 4/4 | 4/4 | — | 8.4 / 8.4 / 8.3 / 8.7 | 13.1 | 15.9 / 15.9 / 15.9 / 10.9 |
| 025_mug | mbox | 4/4 | 4/4 | 4/4 | — | 15.2 / 9.5 / 15.2 / 15.2 | 21.1 | 8.7 / 7.4 / 8.7 / 7.6 |
| 026_sponge | mbox | 4/4 | 4/4 | 4/4 | — | 3.4 / 3.4 / 3.4 / 3.4 | 5.7 | 4.1 / 4.1 / 4.1 / 4.1 |
| 030_fork | mbox | 3/4 | 2/4 | 3/4 | 90（object） | 4.0 / 5.4 / 6.3 / 6.4 | 9.4 | 11.1 / 11.2 / 10.5 / 9.7 |
| 031_spoon | mbox | 0/4 | 4/4 | 2/4 | 45（empty）, 135（empty） | 6.9 / 7.0 / 6.9 / 7.1 | 7.9 | 13.1 / 14.5 / 14.3 / 14.5 |
| 032_knife | mbox | 2/4 | 1/4 | 4/4 | — | 0.6 / 0.6 / 0.6 / 0.6 | 1.9 | 8.5 / 6.8 / 8.4 / 6.6 |
| 033_spatula | mbox | 0/4 | 4/4 | 4/4 | — | 7.9 / 7.9 / 7.9 / 6.6 | 8.7 | 30.5 / 30.7 / 30.5 / 30.7 |
| 036_wood_block | obb | 4/4 | 4/4 | 4/4 | — | 1.8 / 1.8 / 1.8 / 1.8 | 2.1 | 1.8 / 1.8 / 1.8 / 1.8 |
| 037_scissors | mbox | 0/4 | 4/4 | 3/4 | 135（object） | 9.8 / 8.3 / 6.8 / 2.1 | 15.0 | 18.7 / 11.3 / 20.0 / 16.7 |
| 038_padlock | mbox | 4/4 | 4/4 | 1/4 | 0（object）, 90（object）, 135（object） | 6.5 / 8.1 / 8.0 / 8.1 | 9.5 | 3.2 / 3.1 / 3.2 / 3.5 |
| 040_large_marker | obb | 4/4 | 2/4 | 2/4 | 45（timeout）, 90（timeout） | 3.2 / 4.0 / 4.0 / 3.2 | 5.1 | 3.2 / 4.0 / 4.0 / 3.2 |
| 043_phillips_screwdriver | mbox | 0/4 | 4/4 | 4/4 | — | 8.0 / 8.9 / 8.1 / 8.9 | 25.6 | 10.5 / 10.4 / 9.1 / 10.4 |
| 044_flat_screwdriver | mbox | 0/4 | 4/4 | 4/4 | — | 12.6 / 12.6 / 14.3 / 14.3 | 16.8 | 9.8 / 9.7 / 9.8 / 10.0 |
| 050_medium_clamp | mbox | 4/4 | 4/4 | 4/4 | — | 5.7 / 5.7 / 7.7 / 7.0 | 9.6 | 16.2 / 16.3 / 16.3 / 16.3 |
| 054_softball | orig | 4/4 | — | 4/4 | — | 0.7 / 0.7 / 0.7 / 0.7 | 0.8 | — |
| 055_baseball | orig | 4/4 | — | 4/4 | — | 0.2 / 0.2 / 0.2 / 0.2 | 0.4 | — |
| 056_tennis_ball | orig | 4/4 | — | 4/4 | — | 0.4 / 0.4 / 0.4 / 0.4 | 0.7 | — |
| 057_racquetball | orig | 4/4 | — | 4/4 | — | 0.7 / 0.7 / 0.7 / 0.7 | 0.7 | — |
| 058_golf_ball | orig | 4/4 | — | 4/4 | — | 0.7 / 0.7 / 0.7 / 0.7 | 0.7 | — |
| 061_foam_brick | obb | 4/4 | 4/4 | 4/4 | — | 0.9 / 0.9 / 1.0 / 0.9 | 1.8 | 0.9 / 0.9 / 1.0 / 0.9 |
| 065-a_cups | orig | 4/4 | — | 4/4 | — | 3.9 / 4.0 / 3.9 / 4.0 | 7.1 | — |
| 065-b_cups | orig | 4/4 | — | 4/4 | — | 3.9 / 3.9 / 3.9 / 4.0 | 6.8 | — |
| 065-c_cups | orig | 4/4 | — | 4/4 | — | 3.8 / 3.7 / 3.7 / 3.7 | 6.5 | — |
| 065-d_cups | orig | 4/4 | — | 4/4 | — | 4.0 / 4.0 / 4.0 / 4.0 | 7.0 | — |
| 065-e_cups | orig | 4/4 | — | 4/4 | — | 4.0 / 4.0 / 4.0 / 4.0 | 6.8 | — |
| 065-f_cups | orig | 4/4 | — | 4/4 | — | 4.4 / 4.5 / 4.4 / 4.5 | 7.9 | — |
| 065-g_cups | orig | 4/4 | — | 4/4 | — | 4.7 / 4.7 / 4.7 / 4.7 | 8.3 | — |
| 065-h_cups | orig | 4/4 | — | 4/4 | — | 4.5 / 4.5 / 4.5 / 4.5 | 8.0 | — |
| 065-i_cups | orig | 4/4 | — | 4/4 | — | 8.1 / 8.1 / 8.1 / 8.1 | 9.0 | — |
| 065-j_cups | orig | 4/4 | — | 4/4 | — | 5.8 / 6.6 / 5.7 / 8.2 | 9.3 | — |
| 077_rubiks_cube | obb | 3/4 | 4/4 | 4/4 | — | 1.1 / 1.1 / 1.1 / 1.1 | 2.1 | 1.1 / 1.1 / 1.1 / 1.1 |

### 3.2 失敗 9 筆

| 物體 | yaw | 碰撞體 | 判定 | 抬升 cm | 手指 左/右 rad | 規劃接觸角 rad |
|---|---|---|---|---|---|---|
| 030_fork | 90 | mbox | object | 0.0 | 0.622 / 0.591 | 0.647 |
| 031_spoon | 45 | mbox | empty | -0.0 | 0.695 / 0.543 | 0.546 |
| 031_spoon | 135 | mbox | empty | -0.0 | 0.545 / 0.693 | 0.558 |
| 037_scissors | 135 | mbox | object | 0.0 | 0.448 / 0.451 | 0.303 |
| 038_padlock | 0 | mbox | object | -0.1 | 0.376 / 0.390 | 0.424 |
| 038_padlock | 90 | mbox | object | -0.1 | 0.376 / 0.390 | 0.424 |
| 038_padlock | 135 | mbox | object | -0.1 | 0.381 / 0.384 | 0.416 |
| 040_large_marker | 45 | obb | timeout | 0.0 | 0.615 / 0.620 | 0.604 |
| 040_large_marker | 90 | obb | timeout | 0.0 | 0.616 / 0.618 | 0.604 |

失敗原因全部**未查（待驗證假設）**；觀察到的現象：padlock 手指比規劃早停約 0.04 rad 且判定 object 但沒抬起；spoon 一指停在規劃值、另一指多合約 0.15 rad；scissors 兩指都比規劃多合約 0.15 rad；large_marker 判定 timeout（手指未同時符合「停住」與「力矩到上限」）。

## 4. 觀察與未解

- 多 Box 讓不規則物體接觸點距離大幅下降（spatula 30.5→7.9、banana 19.3→8.7 mm，yaw 0），但 pear、mug、flat_screwdriver 仍 12–15 mm；盒狀物與球大多 0.2–4 mm。
- 多 Box 成功筆數比單一 Box 少 2（spoon 4→2、padlock 4→1、scissors 4→3；knife 1→4、fork 2→3）。
- 「接觸點距離超過多少算夾到假體積」門檻**未定**（待使用者決定）。
- 球、圓柱原碰撞體重跑 96/96，與改前 96/96 一致。

## 5. 重現

```bash
export PYENV_VERSION=system ROS_DOMAIN_ID=62; source /opt/ros/jazzy/setup.bash; source ~/webots_ws/install/setup.bash
WEBOTS_GUI=0 ros2 launch llm_label/ros2/grasp_webots_launch.py &
cd llm_label/experiments/sayplan_nl_20261111
python3 collision_obb.py; python3 collision_mbox.py; python3 collision_select.py
python3 grasp_phys_ros2.py --obb collision_obb.json --out grasp_phys_ros2_obb.json
python3 grasp_phys_ros2.py --collision collision_select.json --names <mbox 15 物體> --out grasp_phys_ros2_mbox.json
python3 grasp_phys_ros2.py --names <原碰撞體 24 物體> --out grasp_phys_ros2_orig_contacts.json
python3 grasp_final_report.py
```
依賴（尚未進 git）：`llm_label/exec/grasp_oracle_g17h_lazy_mm2_sgw_fast.py`、`ik_ur5e_webots.py` 及其 g17 鏈（grasp_traj_export.py 用）。
