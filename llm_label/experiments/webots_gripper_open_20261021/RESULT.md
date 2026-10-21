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

## 哪個零件的碰撞外形擋住（虛擬螢幕逐一拿掉 boundingObject，home 姿態，selfCollision TRUE）

方法：`llm_label/exec/diag_gripper_bo_variants.py`（官方 R2025a proto 與 repo 副本內容相同；拿掉＝換成 z+5 m 的 1 mm 方塊）。
接觸點 API 兩版（llm_label_gripper_contact v1/v2）都讀到 0 個接觸點，故改用此法。外觀材質 BrushedAluminium 載入失敗（只影響外觀）。

| 變體 | 張開後 finger (L, R) rad | 淨寬 m |
|---|---|---|
| baseline（不改） | 0.3168, 0.3169 | 0.0749 |
| no_pad | 0.3166, 0.3166 | 0.0750 |
| no_inner_finger | 0.3168, 0.3169 | 0.0749 |
| no_outer_finger | 0.3167, 0.3167 | 0.0749 |
| **no_outer_knuckle** | **0.0, 0.0** | **0.1285** |
| **no_inner_knuckle** | **0.0, 0.0** | **0.1285** |
| no_base | 0.3168, 0.3169 | 0.0749 |
| no_all_gripper | 0.0, 0.0 | 0.1285 |

- 只拿掉外指節（outer knuckle）或只拿掉內指節（inner knuckle）任一個，夾爪就能全開；拿掉其他零件都不行。
  若擋住的是兩組獨立接觸，拿掉一個不會解開 → 數據與「外指節 ↔ 內指節的碰撞外形互擋」一致（左右各一對或其中一側，未區分）。
- 兩者是同一側四連桿的兩根平行連桿。真實夾爪是否在 0.317 rad 處接觸**未驗證**（未比對實體網格），
  但 proto 與 URDF 的關節範圍都設計為可到 0 rad。

## 夾持力（2026-10-21）

- 原廠 2F-140 夾持力 10–125 N（Robotiq 手冊 Table 5-1）；Webots 官方 proto 手指馬達 maxTorque 0.12 N·m，
  以 URDF 連桿幾何（指墊約 0.085 m/rad）**估算**指墊力約 1.4 N（未在 Webots 量測）。官方 proto 由 PR #6165（2023-06，TIAGo 用）加入，PR 未討論力矩或與實機比對。
- selfCollision FALSE + 官方夾爪：糖盒（0.514 kg）合起後抬起未被帶起（位移 −0.016, −0.004, +0.004 m）；杯子抬起 0.074 m。
- 使用者選擇調高力矩：`protos/llm_label/Robotiq2f140GripperLL.proto`（官方 R2025a 複製，只改 PROTO 名稱、兩指 maxTorque 0.12→0.85、
  網格/BrushedAluminium 改指官方網址），world `worlds/llm_label_traj_viewer_noselfcol_ll.wbt`。
- 虛擬螢幕驗證（traj_moveit_O1_v2_bullet_acm，輸出於 scratchpad，未入 data）：下探到位、糖盒位移 (−0.0248, −0.0011, +0.0917) m
  ——被夾起（抬起 0.1 m 沿 75° 接近方向，理論垂直 0.0966、水平 0.0259）。其他物體位移 0。

### 桌面重跑三條 MoveIt 軌跡（使用者執行，world `llm_label_traj_viewer_noselfcol_ll.wbt`，2026-10-21 21:43–21:44）

輸出：`data/eval/llm_label_geo_stkb3/stkb3_scene0001/traj_moveit_<Oi>_v2_bullet_acm_ll_run.json`。
⚠ 檔內 `build_meta.world` 是 controller 寫死的字串 `worlds/llm_label_traj_viewer.wbt`，**不是實際使用的 world**；實際 world 依使用者執行的指令。
⚠ 事件的 `finger_pos` 是馬達目標值（getTargetPosition），不是感測值。

| 目標 | 各段 ok（規劃/開/下探/合/抬起） | 下探最大關節誤差° | 抬起最大關節誤差° | 目標位移 (dx, dy, dz) m | 其他物體位移 m |
|---|---|---|---|---|---|
| O1 糖盒 0.514 kg | T/T/T/T/T | 0.49 | 0.49 | (−0.0248, −0.0011, +0.0917) | 布丁盒 0、杯子 0 |
| O2 杯子 0.013 kg | T/T/T/T/T | 0.49 | 0.49 | (−0.0002, −0.0013, +0.0732) | 布丁盒 0、糖盒 0 |
| O0 布丁盒 0.187 kg | T/T/**F**/T/**F** | 4.49 | 5.40 | (+0.0114, +0.0074, 0.0) | 糖盒 (+0.0217, +0.0566, −0.0559)、杯子 0 |

- O1 與虛擬螢幕驗證結果相同（位移到小數第 4 位一致）。
- O2 杯子垂直位移 0.073 m，抬起 0.1 m 沿 90° 接近方向理論垂直 0.1 → 抬起途中有 0.027 m 的差距，原因**未量測**（待驗證假設：杯子在指間下滑）。
- O0：下探段到不了目標（誤差 4.49°），下探結束時布丁盒與糖盒一起被推了約 (+0.011, +0.008) m；抬起後糖盒掉下 0.056 m、側移 0.057 m（從布丁盒上滑落），布丁盒沒被抬起。
  與「上面壓著糖盒」及「MoveIt 下探時不含目標/糖盒仍在場景」的設定一致；夾爪實際碰到哪個物體**未量測**。

### 杯子抬起少升 0.027 m 的量測（probe，虛擬螢幕，2026-10-21）

world `worlds/llm_label_traj_probe_noselfcol_ll.wbt`（= `_noselfcol_ll` 只換 controller 為 llm_label_traj_probe）；每個模擬步記錄。
輸出：`data/eval/llm_label_geo_stkb3/stkb3_scene0001/traj_moveit_{O2,O1}_v2_bullet_acm_ll_probe.json`。
probe 修正：原以 getFromId 掃描找不到夾爪 PROTO 內部 Solid（舊輸出 `traj_O1_v2_bullet_acm_probe.json` parts_found 為空、open_gap null，**無效**），
改為從 toolSlot 沿節點樹走訪；build_meta.world 改讀實際 world。
一致性：probe 最終物體位移 vs 桌面 `_ll_run.json` 差 0.04 mm（O2）、0.05 mm（O1）；開爪淨寬 0.1285 m（同先前量測）。
指墊內側淨寬 = 左墊法向上兩墊中心距 − 0.0075。

| 時點 | O2 杯子：finger rad / 淨寬 m / 指墊中點 Δz / 杯子 Δz | O1 糖盒：finger rad / 淨寬 m / 指墊中點 Δz / 糖盒 Δz |
|---|---|---|
| 合爪 2 s 結束（抬起開始） | 0.135 / 0.1055 / 0 / 0 | 0.198、0.213 / 0.0950 / 0 / 0 |
| 抬起中段 | t=13.600：0.434 / 0.0529 / +0.0114 / +0.0003 | t=10.624：0.195、0.220 / 0.0948 / +0.0200 / +0.0198 |
| 抬起結束 | 0.414、0.419 / 0.0566 / +0.0843 / +0.0732 | 0.193、0.227 / 0.0945 / +0.0923 / +0.0918 |

- 杯子：合爪 2 s 結束時淨寬 0.1055（杯寬 0.057）→ **指墊還沒碰到杯子**；手指停在 0.135 rad 不動。
  合爪期間指墊最低點 z 從 0.0073 降到 **−0.0008**（桌面 z=0）後停住 → 數據與「合爪時指墊往下掃、碰到桌面卡住」一致（接觸本身未直接量到；接觸點 API 讀不到）。
  抬起開始後手指才繼續合到 0.41 rad，杯子在指墊中點已上升約 0.011 m 後才開始被帶起；之後杯子與指墊的高度差固定在 0.011 m（t ≥ 13.92 不再變化，**夾住後沒有下滑**）。
- 糖盒：合爪結束時已夾住（淨寬 0.095 ≈ 糖盒寬 0.093），抬起全程與指墊同步（差 ≤ 0.0006 m）。
- 杯子總升高 0.0732 vs 理論 0.1 的差：0.011 來自「抬起開始後才夾住」；其餘 0.016 是指墊中點本身只升 0.0843（手指合起時指墊位置隨連桿改變，未分解）。
- grasp_gen 的桌面淨空只檢查**開爪**指墊（≥ 0.005 m）；合爪過程指墊會往下移（本例 0.0081 m），未檢查。
