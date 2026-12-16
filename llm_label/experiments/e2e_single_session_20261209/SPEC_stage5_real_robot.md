# SPEC 第五段：v2 流程改成實機模式（草稿，待使用者確認；2026-12-09）

使用者 2026-12-09：「之後實機跟測試都用這個流程跑」；給了實驗室控制實體手臂的範例 UR_connect_test.py、UR_function.py；同意「手臂 ur_robot_driver、夾爪 63352 socket」方向（「好」）。
★ 全部新檔；e2e_session_v2.py 與其 worker／wrap 不改（模擬模式照舊可跑、c1 逐位元比對照舊）。

## 0. 已知事實（附出處）
| 項目 | 內容 | 出處 |
|---|---|---|
| 實體手臂 IP | $UR_IP | 範例 UR_connect_test.py:4 |
| 夾爪介面 | 控制器上 Robotiq URCap socket，port 63352，ASCII：SET ACT／SPE／FOR／POS（0–255）／GTO、GET POS | 範例 UR_function.py:136-196 |
| 範例開／合爪值 | 開 POS 3（SPE 0、FOR 255）；合 POS 230（SPE 255、FOR 255） | 範例 UR_function.py:159-185 |
| ur_robot_driver 執行我們的軌跡 | URSim 5.26.3 上 7 段全部 error_code=0，段內最大誤差 0.6536° | SPEC_ursim_exec.md §8 |
| 3090 Docker Jazzy 檢查器 | 與本機 12 題逐輪一致 | SPEC_real_robot_consistency.md §5 |
| 相機位姿 | v2 已是 FK(實測關節)×外參，supervisor 真值只做檢查 | e2e_capture.py:62-70,187-192 |

## 1. 待驗證假設（R0–R2 會逐一驗）
- H1：3090 有網卡在 <手臂網段>/24，連得到 $UR_IP 的 30001–30004、29999、63352。
- H2：該 URCap 支援 `GET OBJ`（夾持狀態 0–3，Robotiq 文件定義 2／1＝夾到物體），可對應我們的 detect_grip。
- H3：手臂上的 External Control URCap 已安裝（ur_robot_driver 非 headless 時需要；headless 模式不需要，URSim 用的是 headless）。
- H4：ur_robot_driver 控制中時，63352 夾爪 socket 仍可同時使用（兩者是控制器上不同服務）。
- H5：實機 realsense2_camera 彩色影像編碼為 rgb8（v2 只收 bgr8／bgra8，e2e_capture.py:120-121，需轉換）。

## 2. 新檔
| 檔 | 做什麼 |
|---|---|
| real/probe_net_gripper.py | R0／R1：只讀。測埠連線；送 GET ACT／STA／POS／OBJ（不送 SET） |
| real/gripper_socket.py | 夾爪轉接：open()、close(pos, spe, force)、wait_done()、obj()（GET OBJ）、pos()；逾時與回應格式不符一律 raise |
| real/hw_real.py | 與 e2e_capture.Hw 同介面：手臂走 ur_robot_driver `/scaled_joint_trajectory_controller/follow_joint_trajectory`、關節 `/joint_states`、影像 realsense color topic（編碼轉 bgr8）、夾爪走 gripper_socket |
| real/cam_real.py | 讀 CameraInfo 存 K、畸變、解析度；外參讀手眼標定檔（R4 產生） |
| e2e_session_real.py | 照 e2e_session_v2 的時間軸：t0 同開 move_group、三個 worker、實機驅動＋相機；人工擺場景→按 Enter→拍照（邊拍邊切）→感知→規劃→每段送出前人工確認→執行；不連 Webots、不用 supervisor |
| run_session_real.sh | 啟動入口（3090 容器內） |

管線段（SAM／hull／MVS／GNN／場景圖／CLIP／規劃）沿用 v2 的 worker 與 wrap，不改。
GNN 權重改用最終權重 full_es（e2e_score_edges.py 已有 --ckpt）。

## 3. 實機上的判定（取代 supervisor 評估層）
| 模擬 | 實機 |
|---|---|
| spawn_scene | 人工擺放，拍照前拍一張全景存檔當紀錄 |
| 抬起檢查（物體 z 上升 ≥ 5 cm，e2e_execute.py:85-89） | 抬起後 GET OBJ 仍為「夾到」→ 繼續；否則 lift_fail 停 |
| 接觸／位姿追蹤、最終判定 | 人工判定（A 是否在 B 上），程式詢問並寫入紀錄 |

## 4. 步驟（每步回報、你確認才往下；全部指令你在 3090 執行）
| 步 | 做什麼 | 會動手臂？ | 時間（依據） |
|---|---|---|---|
| R0 | 網路與埠探測（H1） | 否 | < 1 分鐘（只連線測試） |
| R1 | 夾爪只讀：GET ACT／STA／POS／OBJ（H2） | 否 | < 1 分鐘 |
| R2 | 夾爪開合與換算：空爪開／合各一次，記 POS；再量 POS 與實際開口（尺量）幾個點，得到 CLOSE_POS 0.7（Webots 指關節）↔ 0–255 的換算 | 只動夾爪 | 約 10 分鐘（人工量測） |
| R3 | 手臂：ur_robot_driver 接實機，speed slider 調低（如 10%），只送「目前姿勢 → HOME」一段，每段 --confirm | 是（慢速、單段） | 約 5 分鐘 |
| R4 | 相機：realsense2_camera 起來、讀 CameraInfo（H5）；手眼標定（方法另寫規格） | R4 標定會動 | 標定另估 |
| R5 | 空桌面走 A-3 12 視角拍照：比對 FK 視角名稱是否等於 A-3 名稱、預存手臂剪影和實拍是否對得上 | 是（拍照路徑） | 約 2 分鐘（模擬 capture 51.5 s，實機慢速另計） |
| R6 | 單一物體夾放整條（e2e_session_real） | 是 | 待 R3–R5 後再估 |

本次確認範圍：先寫 R0、R1 的程式（probe_net_gripper.py，只讀），你跑完回報再寫 R2 之後。

## 5. 安全
- 每次動手臂前：急停在手邊、工作區淨空；第一次一律低速＋每段確認。
- 程式遇到任何非預期回應（error_code≠0、夾爪回應格式不符、IK 無解）一律停，不自動重試、不 fallback（範例 compute_ik 失敗會回傳 q_near，不採用）。
- 失敗回復：張爪 → 人工確認 → 回 HOME。

## 6. R0／R1 結果（2026-12-09，3090 neaf-3090，使用者貼的輸出；json 在 3090 real/runs/probe_r0_{1,2,3}.json）
| 次 | 3090 網路狀態 | 結果 |
|---|---|---|
| r0_1 | 只有 Wi-Fi wlp6s0 <3090 Wi-Fi IP>/24；enp4s0 有線有接但無 IP | 7 埠全不通（No route to host／timeout）；ARP $UR_IP INCOMPLETE |
| r0_2 | enp4s0 加 $UR_REVERSE_IP/32＋$UR_IP/32 路由（使用者執行） | 同上；`ping -I enp4s0` 0/3，ARP INCOMPLETE，enp4s0 Link yes 100Mb/s Full |
| r0_3 | 本機 IPv4 出現 $UR_REVERSE_IP/24、Wi-Fi <3090 Wi-Fi IP> 不見（使用者改了什麼未記錄） | 7 埠全通 |

r0_3 內容：
- Dashboard：URSoftware **5.16.0.127960**（2024-04-10）；robotmode RUNNING；safetystatus NORMAL；is in remote control **true**；Loaded program /programs/<未命名>.urp；programState STOPPED。
- 夾爪 63352（只 GET）：ACT 0、GTO 0、STA 0、OBJ 0、FLT 00、POS 3、PRE 000、SPE 128、FOR 255。
- 假設判定：H1 成立（r0_3 狀態下）；H2 `GET OBJ` 有回應＝協定支援，但 ACT 0（夾爪未啟動）時 OBJ 值無意義，語意要 R2 啟動後再驗；H3 無法從 Dashboard 得知（headless 模式不需要）；H4 要到 R3。
- 注意：實機 PolyScope 5.16.0，URSim 測的是 5.26.3，版本不同（ur_robot_driver 對 5.16 的相容性待驗證；可改用 URSim 5.16 對齊）。

## 7. R2 結果（2026-12-09，3090，使用者貼的輸出；json 在 3090 real/runs/gripper_r2b_r2b_1.json）
- r2_1（gripper_r2.py＋gripper_socket.py，SPE 64）、r2_2（同，SPE 0）：都在步驟 1 `TimeoutError`。r2_1 的 SET ACT 1 夾爪有收到（使用者目視「關起來又全開」，r2_2 開始前狀態 ACT 1、STA 3、POS 2）。
- 原因實測（3090 直接連 63352）：`GET` 回 `b'SPE 0\n'`（有換行），`SET SPE 0` 回 `b'ack'`（**無換行**，0.001 s）；readline 讀 SET 會等到逾時。→ 新檔 gripper_socket2.py（recv 緩衝）＋gripper_r2b.py（--spe）。
- r2b_1（SPE 0、FOR 50）ok=True：

| 步 | 指令 POS | OBJ | 實際 POS | 秒 | 開口 mm |
|---|---|---|---|---|---|
| empty_close | 255 | 3 | 226 | 4.214 | 未量 |
| open | 0 | 3 | 3 | 4.102 | 未量 |
| calib | 0 | 3 | 3 | 0.052 | 未量 |
| calib | 50 | 3 | 50 | 0.974 | 未量 |
| calib | 100 | 3 | 100 | 1.132 | 未量 |
| calib | 150 | 3 | 150 | 1.128 | 未量 |
| calib | 200 | 3 | 200 | 1.028 | 未量 |
| calib | 230 | 3 | 226 | 0.768 | 未量 |
| calib | 255 | 3 | 227 | 0.412 | 未量 |
| final_open | 0 | 3 | 3 | 4.314 | 未量 |

- H2：空爪閉合到底 OBJ＝3（到位、沒碰到物體），與 Robotiq gOBJ 定義一致；「夾到物體＝OBJ 2」尚未實測（要夾一個物體）。
- 實際行程：全開 POS 3、全閉飽和在 226–227（指令 230、255 都停在 226–227）；SPE 0 全行程約 4.1–4.3 s。
- 開口寬度沒有量 → POS↔mm 換算表尚未建立。
- R2 補驗（gripper_obj2.py obj2_1，SPE 0、FOR 50，物體由使用者放在指間；--obj-name 照指令範例填「紙盒」，實際物體未另行確認）：
  閉合 cmd 255 → **OBJ 2、POS 73、1.471 s**；張開 cmd 0 → OBJ 3、POS 3、1.469 s。
  → H2 成立：閉合碰到物體停＝OBJ 2、空爪到底＝OBJ 3，可直接對應模擬 detect_grip 的 "object"／"empty"（grasp_phys_ros2.py:97,116）。
  執行映射（依 grasp_phys_ros2.py:9,168 模擬下令全合、開＝0）：合爪＝POS 255、開爪＝POS 0、夾到＝OBJ 2；不需要 POS↔mm 換算。

## 8. 暫停點（2026-12-09，使用者「先暫停 目前不在實機旁」）
- 完成：R0、R1、R2（含 OBJ 2 補驗）、R3a（URSim 5.16.1，見 SPEC_ursim_exec.md §9）。
- 下一步 R3b（實體手臂第一次動）待決：(1) 直接「目前姿勢→HOME」或先單軸小角度；(2) 新啟動腳本 robot_ip $UR_IP、reverse_ip $UR_REVERSE_IP（待驗證）；(3) 教導器速度 10%、急停、淨空。
- 3090 網路：r0_3 時 $UR_REVERSE_IP/24 在某網卡上、Wi-Fi <3090 Wi-Fi IP> 消失；使用者如何設定的未記錄，下次開始前先 `ip -br -4 addr` 確認。

## 9. R3b-1 結果（2026-12-10，3090 neaf-3090，使用者貼的輸出；json 在 3090 llm_label/real_robot/runs/real_*.json）
- 先試 ur_robot_driver（`real_r3b_run.sh`＋`real_jog.py`，docker）：
  - r3b1：輸出接 `| tee | grep` 時畫面無任何輸出；Ctrl-C 後容器未結束（4 分鐘後仍在）、json 未寫出 → 第二次啟動的驅動報 `speed_slider_mask is currently controlled by another RTDE client`、硬體 configure 失敗（r3b1b）。`docker stop` 後恢復。
  - r3b1c（`-it`、不接管線、容器命名 r3b_run）：robot_mode 7、resend 成功、reverse interface 連上；第一段送出後 wrist_3 −26.85 → −21.90（+4.95°），使用者以為沒動並中斷（KeyboardInterrupt）。驅動 log 有校正參數不符 ERROR（未用 ur_calibration）。
- 改用使用者 12-09 給的實驗室範例方式（socket 30003 送 URScript movej、讀即時封包 q_actual bytes 252:300，封包長度 1220）：`real_jog_urscript.py`（a=v=0.1）。
  - r3b1u：wrist_3 −21.90 → −16.91（+5.0°），同樣被中斷。
  - r3b1u2（+10°）：段末誤差 0.0011°，但到位判定逾時（30.19 s）。原因已驗：到位後相鄰讀數最大差 3.8e-5–（中位 5.3e-5）rad，100% ≥ 1e-5，「讀數不變 <1e-5 rad」條件永不成立。t=26.68 s 第一次到目標 0.1° 內。
  - `real_jog_urscript_v2.py`（拿掉該條件；sha f82d8542…）r3b1v2（−10° 再回）：兩段 ok，t_exec 28.99 s／29.32 s，段末誤差 0.002°／0.0013°。**R3b-1 完成。**
- 觀察：速度滑桿 10%、movej v=0.1 rad/s 時，10° 約 29 s，肉眼幾乎看不出動作。
- 決定（使用者 12-10「我已經給你程式了」）：實機手臂控制改走實驗室範例的 URScript socket，不用 ur_robot_driver。
- R3b-2 未做：程式 HOME=[0,−90,90,−90,−90,0]，目前實機 [292.44,−78.47,−114.07,−77.72,87.66,−6.91]，底座差 −292°、手肘差 +204°（手肘換邊），不可直接送。

## 10. R3b-2 結果（2026-12-10，3090，使用者貼的輸出）
- 程式 `llm_label/real_robot/real_home_urscript.py`（sha a5082014…；沿用 real_jog_urscript_v2；v=a=0.5、逾時 300 s）。HOME＝e2e_capture.py:38。
- r3b2（段 shape，底座不動）：q0 [292.29,−78.08,−113.70,−78.12,86.99,−27.54] → [292.29,−90,90,−90,−90,0]，83.88 s，段末誤差 0.0014°，ok。使用者目視：形狀正確（上臂朝上、前臂水平、手腕朝下）→ 控制器回報與實體一致。
- 確認 $UR_IP 即現場手臂：Dashboard popup 出現在現場教導器；序號 20245500657；get robot model 回 UR5；PolyScope 5.16.0.127960。
- r3b2b（--pan 359.5）：shape 段 4.16 s（已在位）；pan 段 +67.20°，35.81 s，段末誤差 0.0026°，ok。
- 未解釋：r3b1v2 結束（wrist_3 −6.91）到 r3b2 開始（−27.54）之間 wrist_3 變 −20.63°、其他軸 ±0.2–0.7°；使用者表示期間沒跑其他程式、沒人動手臂。待查。
- 選 359.5 而非 0：0 需 −292°（線材纏繞風險）；360 落在關節極限 ±360°（待驗證會否保護停止）。

## 11. 實機底座朝向（2026-12-10，使用者目視）
- 模擬：世界＝(−0.4,0,0)＋Rz(180°)·UR Base（12 視角擬合，最大殘差 1.07 mm；ur_macro.xacro:378-384 base_link↔base 亦為 π）。
- 使用者：實機底座關節要轉到約 **315°** 才接近模擬中手臂朝桌子的初始姿態（模擬底座 0°）→ 實機底座相對桌子約差 −45°（實機底座角 ≈ 模擬底座角 + 315°）。
- 315° 為目視估計；底座到桌子的距離（模擬 0.4 m）是否相同未量。兩者都要 R4 量測確認。

## 12. 3090 網路（2026-12-10 修正，使用者執行）
- 網卡：enp4s0＝Aquantia（atlantic，04:d9:f5:60:e7:29）、enp5s0＝Intel（igb，04:d9:f5:60:e7:28）。學校固定 IP $HOST_3090 必須走 Intel。
- 原因（nmcli 讀出）：`ur5e-direct`（$UR_REVERSE_IP，never-default yes）綁在 enp5s0（Intel），啟動就把 Intel 從學校網路切走 → 這也是 12-09／12-10 SSH 斷線的原因。
- 修正：`ur5e-direct` 改綁 enp4s0＋MAC …:29；`Profile 3`（學校）綁 enp5s0＋MAC …:28。結果：enp4s0 $UR_REVERSE_IP、enp5s0 $HOST_3090 同時在，default 走 enp5s0，ping $UR_IP 0% loss。
- Wired connection 1–4 的網卡名與 MAC 互相矛盾（不會啟用），未動。
