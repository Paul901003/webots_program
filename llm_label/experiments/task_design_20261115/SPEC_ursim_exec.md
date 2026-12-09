# SPEC：3090 上用 URSim 跑 UR 驅動並執行一條已算好的軌跡（草稿，待確認；2026-11-26）

使用者：「先跑模擬就好」。對應 SPEC_real_robot_port.md §4 第 1、2 步，手臂換成 UR 官方模擬器 URSim（不接實機、不接夾爪）。
前提（已完成）：3090 容器 llm-arm-jazzy-py310c 的檢查器與本機一致（SPEC_real_robot_consistency.md §5）。

## 0. 先查（不動任何東西，約 1 分鐘）
本機沒有裝 UR 驅動（只有 ur_description），以下各項都要在 3090 容器裡查到才算數：
- ur_client_library 有沒有 start_ursim.sh（UR 官方提供的 URSim 啟動腳本）；它用哪個映像、IP、URCap 版本。
- ur_robot_driver 的 ur_control.launch.py 參數（ur_type、robot_ip、headless_mode、launch_rviz、initial_joint_controller…）。
- 驅動的 controller 名稱、joint 名稱是否與我們的 URDF 一樣（shoulder_pan_joint…wrist_3_joint）。
查到的結果寫進本檔 §6，與下面計畫不符的地方先回報再改。

## 1. 起 URSim（在 3090 主機上，不在我們的容器裡）
- 用 start_ursim.sh（從容器裡複製出來到 ~/start_ursim.sh，主機執行）起 UR5e 的 URSim 容器。
  - 待驗證假設：它會建 docker 網路並給 URSim 一個固定 IP（印象中是 $URSIM_IP）、下載 External Control URCap。以第 0 步讀到的為準。
- 會下載 URSim 映像（大小待第 0 步查到映像名後再估）。
- 不需要開 URSim 畫面：驅動用 headless_mode 自己送程式；開機、放煞車用驅動的 dashboard 服務。

## 2. 起 UR 驅動（我們的容器，--network host）
- ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur5e robot_ip:=<URSim IP> headless_mode:=true launch_rviz:=false
- dashboard 服務：power_on → brake_release。
- 確認：/joint_states 有在發、數值與 URSim 一致；scaled_joint_trajectory_controller 是 active。

## 3. 送軌跡（新檔 llm_label/real_robot/exec_traj_ursim.py，不改既有檔）
- 軌跡來源：存檔 data/eval/llm_label_plan_formal_pp_v5c/nb3_scene0141/00c38940f3986d4c.json 第 1 輪 check_o.trajectory
  （「Put the banana on the tomato soup can」，檢查器判定可執行且正確；pick、place 各 4 段＝各 3 段手臂＋1 段夾爪）。
- 只送手臂段（rrt、cartesian；角度 → 弧度，joint 順序照 URDF）；gripper 段跳過（不接夾爪），只印「此處應開／合爪到 x」。
- 先從 URSim 目前姿勢慢慢移到軌跡起點（home 0,−90,90,−90,−90,0 度）：單點、10 秒。URSim 裡沒有障礙物，所以不做碰撞檢查。
  ⚠ 接實機時這一步不能這樣做（要先確認路徑安全），屆時另寫。
- 每段一個 FollowJointTrajectory goal，時間照存檔的 times；為了安全全部時間 ×2（放慢一半）。每段做完才送下一段。
- 已知：RRT 段末點與下一段直線段起點最多差約 0.1 度（§5 本機量到 0.095 度），控制器會從目前位置內插到新段第一點。

## 4. 量什麼（輸出 llm_label/real_robot/runs/ursim_<tag>.json）
- 每段：goal 是否成功（error_code）、段末實際關節角與指令末點的最大差（度）、執行時間 vs 指令時間。
- 全程以 /joint_states 記錄實際關節角，算每段內「實際 vs 指令內插」最大差。
- 判定：所有段 goal 成功＝通過；差值只記錄，先不設門檻（第一次跑，先看數字再定）。

## 5. 時間（依據）
- 第 0 步約 1 分鐘（只印資訊）。
- 第 1 步：下載 universalrobots/ursim_e-series:latest（大小未查，待驗證）＋從 GitHub 下載 External Control URCap，看 3090 網速
  （之前 llm-arm-jazzy 建置下載幾 GB 在幾分鐘內完成），估 5–10 分鐘；URSim 開機約 1 分鐘（待驗證）。
- 第 3 步：手臂段 6 段（另 2 段是夾爪），存檔時間 3.56＋0.54＋0.54＋1.41＋0.56＋0.56＝7.2 秒，×2＝14.4 秒，加起點移動 10 秒與段間等待，約 1 分鐘。
- 跑完全部關閉：驅動（Ctrl+C）、URSim 容器（docker stop）。

## 7. 程式（2026-11-26 寫好，本機只做語法／匯入／時間檢查，未連驅動）
- llm_label/real_robot/exec_traj_ursim.py、llm_label/real_robot/ursim_run.sh（容器內起驅動→開機→放煞車→等 RUNNING→resend_robot_program→送軌跡→關驅動）。
- 與 §3 的差別：時間放慢改用 ×3（＝Webots 物理模擬 plan_exec_phys.TIME_SCALE 與 grasp_phys_ros2.arm_seg 同一公式），不是 ×2；比 ×2 更慢。
  6 段手臂時間：10.69、1.61、1.61、4.23、1.68、1.68 s（共 21.5 s），加起點 10 s。
- 待驗證（第一次跑才知道）：dashboard 服務名稱 /dashboard_client/{power_on,brake_release,get_robot_mode}、
  /io_and_status_controller/resend_robot_program、get_robot_mode 回傳格式（腳本找 mode=7＝RUNNING）。不符就停下回報。
- ROS_DOMAIN_ID＝61（與檢查器的 60 分開）。

## 6. 第 0 步結果（2026-11-26，3090 容器 llm-arm-jazzy-py310c，使用者貼的輸出）
- 版本：ur_robot_driver 3.10.0、ur_controllers 3.10.0、ur_dashboard_msgs 3.10.0、ur_client_library 2.17.0。
- start_ursim.sh 存在（$(ros2 pkg prefix ur_client_library)/lib/ur_client_library/）。預設 IP_ADDRESS＝$URSIM_IP（§1 假設成立）；
  預設型號 ur5e；URCap 版本 latest（從 GitHub 下載）；PolyScope 5 的埠轉發 30001–30004、29999（dashboard），VNC 只綁 127.0.0.1:5900／6080。
  映像名稱與 docker 網路：第二次 grep（head -40 截斷）沒抓到 → 讀上游同版原始碼
  （github UniversalRobots/Universal_Robots_Client_Library tag 2.17.0 scripts/start_ursim.sh；版本與容器內套件相同，內容未逐字比對容器內檔案）：
  - 映像 universalrobots/ursim_${ROBOT_SERIES}:${URSIM_VERSION}；ur5e → e-series；版本預設 latest → universalrobots/ursim_e-series:latest。
  - 網路：若無 ursim_net 則 `docker network create --subnet=<URSim 網段>/24 ursim_net`；URSim 容器 `--net ursim_net --ip $URSIM_IP`、`--rm -d`。
  - 掛載：${HOME}/.ursim/e-series/{urcaps,ur5e/programs,...}（用 sudo 執行時 HOME 為 /root → /root/.ursim）。
  - 埠轉發 -f：預設 PolyScope 5 為 `-p 30001-30004:30001-30004 -p 29999:29999`（**綁所有介面＝3090 對外 IP 也開**）＋VNC 綁 127.0.0.1；
    -f "DISABLED" 全關。
- scaled_joint_trajectory_controller 6 軸容許誤差都是 trajectory 0.2、goal 0.1（rad）；goal_time 0.0；stopped_velocity_tolerance 0.2。
- 計畫修正：
  1. 不開對外埠：驅動在主機網路，直接連 $URSIM_IP（docker 橋接網路，主機可直達），只留 VNC 綁 127.0.0.1：
     `-f "-p 127.0.0.1:5900:5900 -p 127.0.0.1:6080:6080"`（要看畫面時用 ssh -p 605 -L 6080:127.0.0.1:6080 轉到本機瀏覽器）。
  2. 起 URSim 前先查（唯讀）：3090 上有沒有別的網段已用 <URSim 網段>/24、有沒有 ursim_net／名為 ursim 的容器、ufw 狀態
     （URSim 要反向連回主機 $URSIM_HOST_IP 的 50001–50004 埠，防火牆擋住就連不上）。
  3. URSim 版本用 latest，實際版本與映像 digest 記錄下來（實機的 PolyScope 版本之後再對）。
- ur_control.launch.py 參數有 ur_type、robot_ip、headless_mode、launch_rviz、initial_joint_controller、activate_joint_controller、
  launch_dashboard_client、reverse_ip 等（§2 用到的都在）。
- ur_controllers.yaml：scaled_joint_trajectory_controller 的 joints＝$(tf_prefix)shoulder_pan_joint … wrist_3_joint（tf_prefix 預設空 → 與我們 URDF 同名）；
  容許誤差 trajectory 0.2、goal 0.1（單位 rad，yaml 只印了 shoulder_pan 與 wrist_3 兩行，其餘 4 軸未印）。

## 8. 第 1–3 步結果（2026-12-09，3090 neaf-3090，使用者貼的終端機輸出；結果檔仍在 3090，未帶回本機）
- 執行前本機核對：exec_traj_ursim.py ee643571…、ursim_run.sh 49dec294…、題目檔 00c38940f3986d4c.json eefac1d9…，與 3090 上 `sha256sum -c` 一致（使用者執行，指令含核對步驟）。
- URSim：映像 universalrobots/ursim_e-series@sha256:c80dfb4ec6b554db6d20ba45fb90d0ec056d0303bd3c7a7040a4e8b503eaaf87；Dashboard 回報 URSoftware 5.26.3.140631 (Oct 12 2026)。
- 網頁 VNC：容器內 6080（python3）、5900（x11vnc）有監聽，3090 上 curl 兩個網址都 200；第一個瀏覽器顯示「連線被重置」，換瀏覽器後正常（原瀏覽器原因未查）。
- 驅動：action server 就緒；power_on、brake_release 皆 success=True；robot_mode=7（RUNNING）；resend_robot_program success=True；log 有「Robot connected to reverse interface」。
  （`ros2 control list_controllers | grep` 只印出 joint_state_broadcaster 一行，scaled_joint_trajectory_controller 那行沒印到；但其 follow_joint_trajectory action 存在且 7 個 goal 都被接受、成功，原因未查。）
- 軌跡（nb3_scene0141 第 1 輪，SCALE 3；夾爪段 2 段未送，只記錄「應合爪到 0.413」「應開爪到 0.000」）：

| 步 | 段 | 類型 | 點數 | 指令秒 | 實際秒 | error_code | 段末誤差（度） | 段內最大誤差（度） |
|---|---|---|---|---|---|---|---|---|
| start | — | move_to_start（[-91.71,-98.96,-126.22,-46.29,91.39,-1.78]→HOME） | 1 | 10.000 | 10.05 | 0 | 0.0 | 0.6536 |
| pick(O0) | 0 | rrt | 37 | 10.692 | 10.70 | 0 | 0.0 | 0.4191 |
| pick(O0) | 1 | cartesian | 7 | 1.608 | 1.65 | 0 | 0.0 | 0.4801 |
| pick(O0) | 3 | cartesian | 7 | 1.608 | 1.65 | 0 | 0.0 | 0.4983 |
| place(O0,O1) | 0 | rrt | 16 | 4.230 | 4.25 | 0 | 0.0 | 0.2655 |
| place(O0,O1) | 1 | cartesian | 7 | 1.680 | 1.70 | 0 | 0.0 | 0.4940 |
| place(O0,O1) | 3 | cartesian | 7 | 1.680 | 1.70 | 0 | 0.0 | 0.4806 |

- 結論（只就這 1 題 7 個 goal）：ur_robot_driver 3.10.0＋URSim 5.26.3 能照我們存檔的關節軌跡格式執行，全部 error_code=0；實際秒數比指令多 0.008–0.05 s；段內最大誤差 0.6536°，遠小於控制器容許的 trajectory 0.2 rad（11.5°）。
- 沒測到：夾爪（未接）、碰撞（URSim 無障礙物）、實機的速度／加速度限制與安全設定、與 Webots 執行同一軌跡的末端位置比對。
- exec rc=0；驅動 09:00:21 關閉；`docker stop ursim` 已執行。結果檔（3090）：llm_label/real_robot/runs/ursim_nb3_0141_r1_a.json、ursim_nb3_0141_r1_a_driver.log、~/ursim_nb3_0141_r1_a.log。

## 9. URSim 5.16.1 重跑（2026-12-09，R3a；實機 PolyScope 為 5.16.0，Docker Hub 無 5.16.0 映像，取最接近的 5.16.1）
- 映像 universalrobots/ursim_e-series:5.16.1，Id sha256:fbe79107cec6d68a5c5b14553ef96a57d44f7489d6128406cc3d6909690cf6e7；
  Dashboard 版本字串未留存（印在 tee 之前，使用者未貼），版本以映像標籤為準。
- 同題 nb3_scene0141 第 1 輪、同程式（exec_traj_ursim.py ee643571…、ursim_run.sh 49dec294…），tag nb3_0141_r1_v516。
- power_on、brake_release、resend_robot_program 皆 success=True；robot_mode 7；reverse interface 已連線；exec rc=0，ok=True。

| 步 | 段 | 類型 | 指令秒 | 實際秒 5.16.1 | 實際秒 5.26.3 | error_code 5.16.1 | 段末誤差° 5.16.1 | 段內最大誤差° 5.16.1 | 段內最大誤差° 5.26.3 |
|---|---|---|---|---|---|---|---|---|---|
| start | — | move_to_start | 10.000 | 10.001 | 10.05 | 0 | 0.0001 | 0.7556 | 0.6536 |
| pick(O0) | 0 | rrt | 10.692 | 10.70 | 10.70 | 0 | 0.0 | 0.4779 | 0.4191 |
| pick(O0) | 1 | cartesian | 1.608 | 1.65 | 1.65 | 0 | 0.0 | 0.5161 | 0.4801 |
| pick(O0) | 3 | cartesian | 1.608 | 1.65 | 1.65 | 0 | 0.0 | 0.5007 | 0.4983 |
| place(O0,O1) | 0 | rrt | 4.230 | 4.25 | 4.25 | 0 | 0.0 | 0.2850 | 0.2655 |
| place(O0,O1) | 1 | cartesian | 1.680 | 1.70 | 1.70 | 0 | 0.0 | 0.5193 | 0.4940 |
| place(O0,O1) | 3 | cartesian | 1.680 | 1.70 | 1.70 | 0 | 0.0 | 0.5430 | 0.4806 |

- 結論（1 題 7 goal）：ur_robot_driver 3.10.0 在 5.16.1 與 5.26.3 行為相同（全部 error_code 0、秒數相同到 0.05 s 內、段內誤差 0.29–0.76°，皆遠小於容許 11.5°）。5.16.1 段內誤差每段略大 0.003–0.10°，原因未查。
