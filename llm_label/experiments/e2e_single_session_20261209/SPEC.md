# SPEC：單次開啟、拍照→演算法→執行 一條龍，且可換成實機（2026-12-09，待使用者確認）

使用者 2026-12-09：「模擬環境是只開一次的。開了拍完演算法跑完開始執行任務」「要能夠在實機時把 Webots 中的手臂、相機、環境等等直接換成實際機器」。
★ 全部新檔；既有拍攝／srp／規劃／物理程式不改。

## 0. 現況（讀程式碼確認）
| 段落 | 現在怎麼做 | 綁死 Webots 的地方 |
|---|---|---|
| 拍照 | `controllers/ycb_supervisor_four_view_multi_fast`：Webots supervisor 直接下馬達（send_waypoint）走 12 視角，Webots 相機存圖 | 手臂用 Webots 馬達 API；**相機位姿取自 supervisor 的節點真值**（`camera_node.getPosition()`，L270） |
| 感知 | MobileSAM → hull（含 FK 手臂剪影）→ surface → GNN c4 → 場景圖 → CLIP 名稱，離線、三個 Python 環境 | 讀 `captures_fast` 檔案 |
| 規劃 | Qwen（5090，經通道 http://127.0.0.1:8765）＋ move_group 軌跡檢查 | 無 |
| 執行 | `phys_llm_v5c2_sync.py`：**另開一次** Webots（`grasp_webots_launch.py`，webots_ros2_driver＋ros2_control），依 GT 標註**重新放物體**再執行 | 物體由 supervisor 重放；夾爪力矩走 `/ur5e/gripper_torque_limit`（自製 plugin） |

## 1. 目標架構：管線只碰「硬體介面」，Webots 和實機各自提供同一組介面
| 介面 | 管線怎麼用 | Webots 提供 | 實機提供 |
|---|---|---|---|
| 手臂軌跡 | `FollowJointTrajectory` action | ros2_control `arm_controller`（現有） | ur_robot_driver 的 joint trajectory controller |
| 關節狀態 | `/joint_states` | joint_state_broadcaster（現有） | ur_robot_driver |
| 夾爪開合 | 一個「開／合」介面（新寫轉接層） | ros2_control `gripper_controller`＋力矩 topic（現有） | Robotiq 2F-140 ROS2 driver |
| 相機影像 | `sensor_msgs/Image`＋`CameraInfo` topic | webots_ros2_driver 發布 D455 彩色影像（要新開） | realsense2_camera |
| 相機位姿 | **FK(/joint_states) × 手眼外參**（不再用 supervisor 真值） | 外參＝world 檔 `UR5E_CAMERA` translation/rotation | 手眼校正結果 |
| 碰撞場景／規劃 | move_group（現有） | 同 | 同 |
| **場景擺放、成敗判定** | **管線不准用**，只給評估層 | supervisor（spawn、讀位姿、接觸點） | 人工擺放、人工判定 |

原則：管線程式裡不得出現任何 Webots API 或 supervisor 真值；換實機＝換 launch 檔＋外參檔。

## 2. 一條龍流程（單一 launch，Webots 只開一次）
1. 啟動：Webots（UR5e＋D455＋2F-140）＋ros2_control＋move_group＋相機發布；評估層 supervisor 擺好場景、等落定、記下「拍照前位姿」。
2. 拍照：管線用 move_group 規劃到 A-3 的 12 個視角（同 `selected_view_names(12)`），每到一點等穩定、取一張影像＋當下 joint_states，存成和 captures_fast 相同格式（view_*.png＋pose.json，位姿由 FK×外參算）。
3. 感知：依序呼叫現有 srp 程式（MobileSAM → hull am1 → surface → GNN c4 → 場景圖 → CLIP 名稱），輸出寫到本次 run 目錄。Webots 這段時間保持開著、手臂停在原位。
4. 規劃：Qwen 依指令出計畫＋move_group 檢查（同 P-P 正式設定：mpdp005、range 0.2、MAX_W 0.1285）。
5. 執行：同一個 Webots、同一個場景直接執行；評估層記錄成敗（同 plan_exec_phys_report 規則）。
6. 結束：關 Webots、move_group、通道（同現行規則）。

## 3. 先做的範圍：1 題試通
- 題目：nb3_scene0094（key 0319632906，orange → gelatin_box），現有離線 P-P 與物理皆成功，可逐段對照。
- 一致性檢查（逐段對現有離線結果）：
  a. 12 張影像和 `captures_fast` 同名視角逐像素比（期望相同；不同要先找原因）；
  b. FK×外參算的相機位姿 vs supervisor 真值，位置差、角度差列出（期望 < 1 mm／< 0.1°，超過先停）；
  c. hull voxel 數、場景圖節點與邊、CLIP 名稱 vs 現有離線版；
  d. 計畫與軌跡檢查結果 vs 現有 P-P 紀錄；
  e. 執行成敗 vs 現有物理結果。
- 每段計時（目前沒有單場景各段耗時的量測，時間由這次試通實測，不先估）。

## 4. 這次不做（列出以免誤會）
- 不接實機：只把介面定好、Webots 端照介面實作；實機 launch 檔之後另寫。
- 不重拍全部資料集、不重算正式數字。
- 拍照路徑改走 move_group（現有拍攝是 Webots 直接下馬達）——這會讓手臂實際停的姿態和舊資料略有差異，由檢查 a/b 量出來。

## 5. 已知風險（待驗證）
- webots_ros2_driver 發布的影像和舊 controller 存的 png 可能在色彩／壓縮上不同 → 檢查 a。
- 現有物理 world 的相機 controller 是 `<none>`（不拍照），要新 world 檔開啟相機。
- 感知三個 Python 環境要用子程序依序呼叫；GPU 記憶體要在感知、規劃間釋放。

## 修訂（2026-12-09，段 1 實作時）
- 拍照不用 move_group 現場規劃，改走 A-4 預先規劃路徑 data/viewpoints/planned_paths_multi_n12_x+035.json：它是 MoveIt 以工作空間球為障礙規劃的，不需知道物體、實機可直接用；終點與 A-3 selected_n12 關節差 ≤0.057°（實測）。
- 檢查 a 只能近似比：相機有 noise 0.01，逐像素不可能相同。
