# 執行第 1 階段第四版（夾短邊、接近方向轉到 ⟂ 短邊、夾取深度 = 指墊半長）— 2026-10-20

背景：Webots 執行 stage1b 軌跡（`controllers/llm_label_traj_viewer`，使用者目視）：夾取方向錯、夾爪不夠開、沒夾到。
數據（只印）：O1 sugar_box 短邊 0.048 m 方向正確，但依舊規則（短邊投影到 ⟂ 視線平面）閉合方向與短邊夾角餘弦 0.635，
物體沿閉合方向寬 0.143 m > Robotiq 2F-140 開口 0.14 m。使用者選 (C)：接近方向轉到 ⟂ 短邊、閉合 = 短邊；夾取深度改為指墊後緣貼表面。

指令：`llm_label/exec/stage1d_shortside.py stkb3_scene0001 0`（planning bridge 已啟動）→ `.../O0/stage1d.json`；all_ok = false，未產生軌跡。

## 結果
- pick(O1, view_el30_az135)：u_C 偏轉 50.6°，接近 (−0.03, −0.89, −0.46)，夾取深度 0.035 m，沿閉合方向寬 0.048 m；
  δ = 0～0.070 m 全部 0 組 IK 解。
- 診斷（只印）：(C) 規則下 O1 在 12 個視角（偏轉 13.8°～69.2°）、200 種子 × 兩閉合軸正負號：IK 解全部 0。

## 可達距離（只印）
| 項目 | 離肩關節 (−0.4, 0, 0.163) 距離 |
|---|---|
| O0 pudding_box 質心 | 水平 0.881 m |
| O1 sugar_box 質心 | 水平 0.880 m |
| O2 cups 質心 | 水平 0.819 m |
| stage1b 可達的 pick(O1) 預備點 toolSlot | 0.688 m |
| stage1b 可達的 place(O1) 預備點 toolSlot | 0.315 m |
| stage1b 可達的 pick(O0) 預備點 toolSlot | 0.697 m |
| stage1d 無解：正上方接近 toolSlot | 0.928 m |
| stage1d 無解：view_el30_az135 偏轉後 toolSlot | 0.927 m |
| 20000 組隨機關節角 toolSlot 最遠 | 0.969 m |

## 事實
- 物體質心離肩水平 0.82–0.88 m，在手臂可達範圍邊緣。O1 短邊方向 ≈ 世界 x（−1.0, 0.03, 0）＝ 指向/背離手臂，
  與短邊垂直的接近方向不能從手臂側伸過來，toolSlot 需到 0.93 m，12 個視角皆無 IK 解。
- stage1b 可達的姿態都是從手臂側往外接近（toolSlot 0.69–0.70 m）。

---

# 短邊不可達改夾長邊（`--axes short,long --tag e`）+ MoveIt/Webots 夾爪模型一致性 — 2026-10-20

指令：`llm_label/exec/stage1d_shortside.py stkb3_scene0001 0 --axes short,long --tag e` → `.../O0/stage1e.json`（all_ok = false）
- pick(O1)：短邊（寬 0.048 m）δ 15 個全 0 IK；長邊（寬 0.093 m ≤ 0.12）接近 (0.936, −0.028, −0.351)（偏轉 34.4°），
  δ 17 個每個有 IK 解，但 34 個候選全部在預備點 MoveIt 碰撞。接觸對次數：camera_link↔wrist_1_link 17、forearm_link↔left_inner_knuckle 15、
  forearm_link↔左/右 inner_finger_pad 各 14、camera_link↔forearm_link 12、forearm_link↔right_inner_knuckle 8、左/右 inner_finger_pad↔wrist_1_link 各 7。

## MoveIt 與 Webots 夾爪模型一致性（`llm_label/exec/diag_moveit_fk.py`，只印）
同一組關節角，MoveIt /compute_fk vs Webots 鏈（webots_tool_slot_transform_world → Ry(π/2)Rx(−π/2) 夾爪掛載）：

| 關節角 | 項目 | Webots 鏈 | MoveIt |
|---|---|---|---|
| home [0,-90,90,-90,-90,0] | toolSlot / tool0 原點 | (0.092, 0.134, 0.488) | (0.092, 0.133, 0.488) |
| home | 夾爪根 x/y/z 軸 | (−1,0,0)/(0,1,0)/(0,0,−1) | (−1,0,0)/(0,1,0)/(0,0,−1) |
| home | TCP（toolSlot +y 0.177）/ 兩指墊中點 | (0.092, 0.134, 0.311) | (0.092, 0.133, 0.311) |
| stage1b pick(O1) 預備點 | toolSlot / tool0 原點 | (0.271, 0.150, 0.205) | (0.271, 0.150, 0.205) |
| stage1b pick(O1) 預備點 | 夾爪根 x 軸 | (−0.014, −0.455, 0.890) | (−0.014, −0.455, 0.890) |
| stage1b pick(O1) 預備點 | 夾爪根 y 軸 | (−0.655, −0.668, −0.352) | (−0.655, −0.668, −0.352) |
| stage1b pick(O1) 預備點 | 夾爪根 z 軸 | (0.756, −0.588, −0.289) | (0.756, −0.588, −0.289) |
| stage1b pick(O1) 預備點 | TCP / 兩指墊中點 | (0.404, 0.046, 0.154) | (0.405, 0.046, 0.153) |

- 事實：兩模型夾爪根位姿一致（位置差 ≤ 1 mm、軸到小數第 3 位相同）；D_TCP = 0.177 m 與 MoveIt URDF 的兩指墊中點一致（差 ≤ 1 mm）。
- 因此 MoveIt 的「手指↔前臂」碰撞不是 MoveIt/Webots 夾爪掛載不一致造成的（掛載已驗證一致）；Webots proto 內指墊實際位置仍未直接量測。

---

# MoveIt /check_state_validity 與 FCL 直接量測不一致 — 2026-10-20

方法：同一份 URDF（move_group robot_description）碰撞網格、同一組 MoveIt /compute_fk 連桿位姿，以 FCL（trimesh CollisionManager）
直接做自碰撞，扣掉 SRDF disable_collisions；對照 MoveIt /check_state_validity（group ur5e_arm）。
工具：llm_label/exec/diag_urdf_links.py → diag_moveit_fk_all.py → diag_fcl_vs_moveit.py；diag_check_validity.py；diag_validity_full.py。

| 姿態 | FCL 直接量測（扣 SRDF 免檢查） | MoveIt 判定與前幾個接觸對 |
|---|---|---|
| home | 無 | valid |
| 長邊 IK 解 sgn1_0 | camera_link↔wrist_1_link | invalid：camera_link↔wrist_1_link、forearm_link↔左右指節/指墊 |
| 長邊 IK 解 sgn-1_1 | 無 | invalid：camera_link↔forearm_link、forearm_link↔左指墊/指節 |
| stage1b pick(O1) 預備點 | 無 | invalid：forearm_link↔右手指各部 |
| stage1b pick(O1) 下探末端 | 無 | invalid：forearm_link↔左右指節 |
| stage1b place(O1) 預備點 | 無 | invalid：upper_arm_link↔左右手指 |
| stage1b place(O1) 下探末端 | 無 | invalid：upper_arm_link↔左右手指 |
| stage1b pick(O0) 預備點 | camera_link↔wrist_1_link、右指墊↔table_link | invalid：camera_link↔wrist_1_link、forearm_link↔左手指 |
| stage1b pick(O0) 下探末端 | camera_link↔wrist_1_link、右手指 4 部位↔table_link | invalid：O0↔右指墊/指節、wrist_1↔camera、forearm_link↔forearm_link … |

另：前臂網格 ↔ 夾爪各部位最短距離（sgn1_0）0.114–0.277 m，相機 0.070 m（diag，只印）。
夾爪關節明確設 0 與只給手臂 6 關節，MoveIt 判定與接觸對完全相同（diag_validity_full.py）。全零姿態 MoveIt 回報 forearm_link↔forearm_link 等同名接觸對。

## 事實
- MoveIt 回報的「手臂連桿 ↔ 夾爪手指」接觸，在同網格、同位姿的 FCL 直接量測中都不存在；stage1b 的 pick(O1)、place(O1) 4 個姿態 FCL 無碰撞。
- FCL 與 MoveIt 都同意的真實碰撞：camera_link↔wrist_1_link（sgn1_0、pick(O0) 兩姿態）；pick(O0) 手指↔桌面（FCL）。
- MoveIt 為何回報不存在的接觸：成因未查【待驗證假設：MoveIt 碰撞環境中夾爪（mimic 關節）連桿的變換與 compute_fk 不一致】。
- 影響：stage1c / stage1d / stage1e 以 MoveIt 判定拒絕的候選，部分是誤判，結論需以 FCL 重檢。

## 更正（2026-10-20，使用者指出 FCL 並非完全正確）
- 上節「MoveIt 回報不存在的接觸」的說法撤回。正確陳述：**MoveIt /check_state_validity 與本專案 trimesh/python-fcl 直接量測結果不一致，
  哪一方正確未驗證**。
- move_group 未設定 `collision_detector` 參數（`ros2 param get` 回 "Parameter not set"）→ 使用 MoveIt 預設碰撞檢測器
  【MoveIt 2 預設為 FCL，依文件，待核對】→ 兩邊可能都是 FCL，差異來源（輸入位姿/網格處理/ACM/狀態）未查。
- FCL 網格對網格以三角面 BVH 檢查表面相交，一個網格完整包在另一個網格內部時不會回報碰撞【一般已知限制，本專案未實測】。
