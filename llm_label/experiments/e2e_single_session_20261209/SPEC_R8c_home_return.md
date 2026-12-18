# SPEC_R8c：實機從拍照 HOME 出發、成功後走規劃好的回家路徑、失敗停住交人工；執行端讀關節改常開連線

★ 2026-12-16。使用者 12-16 定案（「好」×2）：
- 不再走模擬 HOME；規劃起點＝拍照 HOME。
- 成功：規劃時多算一段回拍照 HOME（MoveIt，物體在搬完後的位置），執行照走。找不到 → 不可執行（不出現 Enter #2）。
- 失敗：stopj、印姿勢與夾爪狀態後結束；不倒退、不開爪、不詢問。使用者人工處理現場後跑 `real_moveit_home.py` 回家。
- 執行端讀關節改 capture v10 的常開連線。
舊檔全部不動，全部新檔。（本檔 12-16 早先草案的「倒退／夾著回家」設計已被使用者否決，已刪。）

## 0. 現況（讀碼）
- 規劃起點：plan_formal_pp_bbox.py:212 `home = proc.ask(cmd="home")["q"]`；oracle 回 G17.S1.HOME_DEG＝模擬 HOME [0,−90,90,−90,−90,0]（grasp_oracle_g17c.py:69–70）。
  home_check（official oracle :98）以同一 HOME 在 3 cm 圓角方塊下檢查。實機因此多走「拍照 HOME→模擬 HOME」（real_r8_exec.py:126）。
- 規劃不含回家：plan_check_g17.check（:124–170）逐步 step，最後一步退完即結束。
- 實機 oracle 鏈：w_oracle_pp_real.py → w_oracle_pp.py → grasp_oracle_pp_bbox_rangemax_maxw1285.py → … → `sys.stdin = OFF._Stdin(sys.stdin); OFF.O17c.main()`
  （…_exact_bbox.py:51–52）。O17c.main 的 S＝OFF._ST["S"]（faithful_v5_round 伺服器；plan_joint＝全部物體 3 cm 放大＋TABLE_PAD）。

## 1. 規劃端（新檔）
1. `wrap/w_oracle_pp_real_r8c.py`：先把 sys.stdin 包一層 `_Home`，再原樣 exec w_oracle_pp_real.py（鏈內 OFF._Stdin 會再包在外面 → 每行先經 `_Home`）。`_Home` 只攔三個指令，其餘原樣交下去：
   - `home` → 回 REAL_HOME_DEG（環境變數，JSON 6 個角度）。
   - `home_check` → 暫時把 OFF.S1.HOME_DEG 換成 REAL_HOME_DEG 呼叫原 OFF.home_check，結束換回。
   - `go_home`（新）：{scene, present, moved, on, q} → 場景載入與搬移同 O17c.main:75–80（GG3.load_scene、O11.apply、F.obj_msg，皆取模組上目前的函式，含鏈上的替換）
     → G17.setup → S.ctx＝空 → G17._rpc plan_joint（start q、finger 0、goal REAL_HOME、PLAN_TIME／PLAN_ATTEMPTS 同放置）→ S.clear。
     回 {ok, traj:[{kind:"rrt", finger:0, points, times}]}；失敗回 {ok:false, error_code, precheck}。
2. `wrap/w_plan_pp_r8c.py`：＝w_plan_pp_r8.py 原樣 exec，只換兩處（各斷言恰好一次）：oracle 換 w_oracle_pp_real_r8c.py；`plan_check_g17.step` 包一層記錄最後狀態、
   `SF2.sp_check` 包一層：可執行（全部步驟成功）時以最後狀態呼叫 go_home，結果放 `check_o["home"]`；最後狀態手上還有物體 → home＝{ok:false, reason:"holding"}。
   LLM 迴圈、回饋、判定一字不改（回家路徑不影響 LLM 輪次）。
3. `e2e_session_r8c.py`／`run_session_r8c.sh`：＝r8b，規劃 wrap 換 w_plan_pp_r8c；run_session_r8c.sh 第 1 個參數＝REAL_HOME_DEG（JSON），export 給整條鏈。

## 2. 執行端（新檔）
`real_robot/real_r8_exec_v2.py`：＝real_r8_exec.py，差別：
1. 讀關節＝real_r5_capture_v10.Stream（常開連線）。
2. 不走模擬 HOME：斷言軌跡起點＝拍照 HOME（--capture-plan 的 metadata.home_deg）。
3. 閘門多一條：`check_o.home.ok`。計畫走完 → 走回家段 → 問使用者是否完成。
4. 失敗：stopj → 印姿勢、夾爪狀態、「請人工處理後跑 real_moveit_home.py」→ 結束。不詢問、不開爪、不倒退。

`real_robot/r8/run_r8c.sh`：＝run_r8b_v3.sh，session 換 r8c（帶 REAL_HOME_DEG）、Enter #2 閘門多 home.ok、執行換 exec_v2。

## 3. 失敗後回家：`real_robot/real_moveit_home.py`（新檔）
讀目前姿勢（常開連線）→ 容器內 move_group（bracket_v2 模型）＋桌面（同規劃的 TABLE_PAD），不放任何物體 → plan_joint 目前姿勢→拍照 HOME →
RViz 顯示 → Enter → servoj 執行。限制：不知道桌上物體（由使用者先清開）。

## 4. 驗證（先小後大）
1. 本機（不動手臂）：r6a1 舊照片＋同題 → 計畫起點＝拍照 HOME、`check_o.home.ok`；回家路徑用 bracket_v2 模型逐點重檢 0 碰撞。
2. 3090 乾跑 run_r8c --from-session r6a1 --no-exec。
3. 3090 實機一題，--step。

## 5. 檔案（全部新檔，2026-12-16）
| 檔 | 在哪跑 | 內容 |
|---|---|---|
| wrap/w_oracle_pp_real_r8c.py | 規劃容器 | §1.1 |
| wrap/w_plan_pp_r8c.py | 規劃容器 | §1.2 |
| e2e_session_r8c.py、run_session_r8c.sh | 規劃容器 | §1.3 |
| real_robot/real_r8_exec_v2.py | 3090 主機 | §2 |
| real_robot/r8/run_r8c.sh | 3090 主機 | §2（＝run_r8b_v3.sh＋3 處替換＋report provenance） |
| real_robot/real_moveit_home.py | 3090 主機 | §3 主程式 |
| real_robot/real_moveit_home_plan.py | 容器 | §3 規劃（faithful_v5_round.Server、無物體、PLAN_TIME 10／ATTEMPTS 10＝grasp_llm3.py:34） |
| real_robot/r8/moveit_home_inner.sh、r8/rviz_home_pub.py | 容器 | §3 move_group＋規劃＋RViz 循環播放 |

## 6. 結果
### 6.1 本機：規劃鏈（不連 5090；LLM＝假伺服器回放 r8b_sim_004803 同題第 1 輪原始輸出，測試腳本在 scratchpad）
E2E_RUN＝runs/r8c_test1（r8b_sim_004803 感知產物副本，不含舊規劃輸出）；同題 direction「Put the object to the right of the white cube on the black bottle.」。
- home_check：valid True、home_deg＝[−44.57, −98, 90, −82, −90, 0]；計畫第一段起點＝拍照 HOME。
- 計畫 pick(O2)→place(O2,O0)，r1 可執行；回家路徑 ok：24 點、2.26 s（規劃 0.27 s）。終點與拍照 HOME 各軸差最大 0.056°（RRT 輸出終點即如此，未查原因；執行端起點容許 2°）。
- 支架模型（bracket_v2）逐點重檢（real_traj_collcheck.py，0.5° 內插）：計畫 6 個手臂段＋回家段共 7 段、371 姿勢，碰撞 0。
### 6.2 本機：執行端 exec_v2（假 30003 封包伺服器，不連手臂／夾爪）
- 現場姿勢＝拍照 HOME → 閘門與起點檢查通過，停在夾爪連線（預期，本機無夾爪）。
- 現場姿勢底座偏 3.57° → raise「離拍照 HOME 3.57° > 2.0°」。
- 未測：實際動作、失敗分支（stopj／印狀態）— 需 3090。
### 6.3 本機：real_moveit_home_plan.py（move_group bracket_v2，無物體）
- 起點＝6.1 計畫最後姿勢 → ok，19 點、1.78 s（規劃 0.23 s），重規劃 0 次；終點與 HOME 差最大 0.053°。
- 未測：容器／RViz／主機端執行 — 需 3090。
### 6.4 本機：整個 session_r8c（舊照片 r6a1 每 3 s 餵 1 張＋v5 逐張轉換＋假 LLM 回放＋run_session_r8c.sh；run＝runs/r8c_sim_020435）
- session rc 0、v5 rc 0；session_meta script＝e2e_session_r8c.py、real_home_deg＝拍照 HOME。
- 計畫同 6.1（pick obj1→place black_bottle），起點＝拍照 HOME，回家路徑 ok（23 點）。
- run_r8c.sh 乾跑（--from-session）改為舊照片一次全部複製（原每 13 s 一張，無依據）。使用者 12-16：乾跑時間沒有意義 → 乾跑只驗功能，時間不記不比；時間只看實機。
- run_r8c.sh 清理修正（使用者 12-16：Ctrl-C 後 3090 的 8765 仍被佔）：本機 trap_test 重現「清理中 docker stop 等待時再按 Ctrl-C → 清理中斷、通道殘留」；改為清理開頭忽略 INT/TERM、第一步先關通道；修正版同測試通道已關。3090 那次殘留是否即此情況＝待驗證假設（無那次紀錄）。

## 7. R8d：去掉排程造成的等待（草案，使用者 12-16「好」＝先讀碼寫規格；本節待確認後才動手）
### 7.1 稽核：關鍵路徑上非演算法的等待（本機 r8c_sim_020435 session_meta.timeline／session.log；3090 未分段量）
| # | 位置 | 現在 | 本機 | 真正的資料依賴 |
|---|---|---|---|---|
| 1 | 規劃程式啟動 | wait_go.sh 等感知完成才啟動 w_plan：import、tokenizer、oracle 子程序（import 鏈＋預載場景＋夾爪標定）、範例檢查 | 74.0→80.6 s＝6.6 s | 只有「題目檔、場景圖／形狀」需感知輸出 |
| 2 | 規劃結束 | 規劃程序結束 → run_with_move_group 關 move_group → session 容器結束，run 腳本才往下 | 83.9→87.6 s＝3.7 s | 無（可移到最後） |
| 3 | 顯示 | session 結束後才 viz_seg_grid、才 docker 起 RViz，再寫死 sleep 5 | ≥5 s＋docker＋畫圖 | 分割圖只需實例遮罩（感知第 11 步）；RViz 只需機器人模型 |
| 4 | 執行 | Enter #2 後才啟動 exec、連手臂（30003）與夾爪（63352） | 未量 | 無 |
| 5 | 失敗回家 | real_moveit_home 重開 move_group | 約 9 s（本機 mhome_t1） | 只需機器人模型 |
已同時進行（不改）：拍照、逐張轉換、Qwen 通道、session 容器、SAM／MVS／主感知常駐模型（第 0 s 起）。
演算法依序（不能改）：12 張到齊才 hull／MVS；感知第 3→13 步前後依賴；LLM 每輪依上一輪回饋。

### 7.2 讀碼：oracle 場景預載能否延後（#1 的關鍵）
- 預載在 grasp_oracle_g17h_lazy_mm2_sgw_fast_box.py:35–43：import 時 `_PRE = {sc: GG3.load_scene(sc) for sc in ORACLE_PRELOAD}`，空就 raise；
  之後 load_scene_pre 只查 `_PRE`。此時的 GG3.load_scene＝grasp_oracle_pp_bbox.load_scene_pp（pp_bbox.py:42 在 import OFF 前設定；w_oracle_pp 把 SG／SH 換成 E2E_RUN）。
- hull 鏈 load_pre_rec（…line4gc_hull.py:52–58）包的是 load_scene_pre（查表後登記 id），apply_rec 只認登記過的 sg → 延後寫入 `_PRE` 不影響登記（登記發生在查表時，不在 import 時）。
- 前例：grasp_oracle_gg_convex_tri_single.py:27–29 在 import 後直接寫 `OB._PRE[sc]`。專案內其他模組不讀 `_PRE`（grep）。
- 結論（讀碼）：可延後。做法＝以 import 時同一個函式（sys.modules["grasp_oracle_pp_bbox"].load_scene_pp）在收到新指令 `load_scene` 時寫入 `BOX._PRE[sc]`；
  需改的只有 box.py:36–37「空就 raise」（以載入器替換原始碼該兩行，斷言恰好一次，同 w_oracle_pp 做法）。⚠ 12-08 曾因 import 順序改變出錯 → 新做法不改 import 順序，只延後填表。

### 7.3 新時間軸（Enter #1 時一次開）
| 元件 | 第 0 s 做 | 等什麼 | 之後 |
|---|---|---|---|
| move_group（session 容器內） | 啟動 | — | 一路開到結束（規劃、失敗回家共用） |
| 規劃程序 | import、tokenizer、Qwen 通道就緒檢查前的全部、oracle 子程序（import 鏈、夾爪標定、READY） | go（感知第 13 步完成） | oracle `load_scene`（≈1 s 內）→ 原 main 主迴圈（題目、home_check、範例、6 輪，一字不改）→ 回家路徑 → 不結束，改常駐等「回家請求」 |
| RViz（容器） | 機器人模型 | 實例檔（pp_shapes）／規劃紀錄出現 | 出現就補上；回家路徑出現就播 |
| 分割圖 | — | 感知第 11 步（實例遮罩） | 立刻畫、eog 開 |
| 執行程式 | 連 30003（常開）與夾爪 | Enter #2 | 執行；失敗 → 提示人工處理 → Enter → 向常駐規劃程序要回家路徑（約 2 s）→ RViz 播 → Enter → 走 |
| 清理（trap） | — | 結束／失敗／Ctrl-C | 忽略 INT；依序關：通道 → 執行連線 → 規劃程序與 move_group（session 容器）→ RViz 容器 → eog；最後檢查 8765、move_group、容器無殘留，有就印出 |
拿掉 sleep 5。

### 7.4 檔案（全部新檔；r8c 各檔不動）
run_r8d.sh、e2e_session_r8d.py＋run_session_r8d.sh、wrap/w_plan_pp_r8d.py（預熱＋等 go＋常駐回家服務）、wrap/w_oracle_pp_real_r8d.py（延後載入場景＋go_home）、
r8/rviz_live_pub.py（等檔案再發布）、real_r8_exec_v3.py（預先連線、失敗後經常駐規劃回家）。

### 7.5 驗證
1. 本機：同一組 r6a1 照片＋同題，假 LLM 回放 → r8d 與 r8c 的規劃紀錄除時間欄位外逐欄相同（rounds、軌跡、home）。
2. 本機：timeline 比對 r8c_sim_020435（go→第 1 輪開始應由 6.6 s 降到約 1 s；session 結束不再等 move_group 關閉）。
3. 本機：假手臂注入失敗 → 回家請求 → 結束後 ps／ss 無殘留。
4. 3090：正式任務一次（--step）。

### 7.6 本機結果（session 部分；r8d_sim_025008 對 r8c_sim_020435，同照片 r6a1、同題 direction、假 LLM 回放同一輸出、餵照片每 3 s）
| 項目 | r8c | r8d |
|---|---|---|
| 預熱（tokenizer、oracle import／標定／READY） | GO 之後才做 | 第 0 s 起，+4.1 s 完成（拍照期間） |
| GO → 第 1 輪結果 | 73.93→83.93 s＝10.0 s | 74.00→79.23 s＝5.2 s |
| GO → run 腳本可往下（r8c＝容器結束；r8d＝plan_ready.json） | 73.93→87.61 s＝13.7 s | 74.00→79.26 s＝5.3 s |
| load_scene（延後載入） | — | 0.002 s；GO→load_scene 1.9 s（main 開頭：讀題目、check_mg、LLM info 等，原程式不改） |
| 失敗回家請求（常駐 oracle，無物體） | 需重開 move_group（約 9 s） | 往返 0.1 s（規劃 0.084 s），19 點 |
| 規劃紀錄比對 | — | 排除時間欄位與 RRT 路徑點（RRT 隨機，兩次 r8c 本身也不同：24／23 點）後，只剩 6 個計時欄位不同（t_plan_joint、t_geometry、t_setup、t_A、t_convex、t_cartesian）；計畫、輪次、回饋、夾取候選、ids、home ok 全同 |
| 結束後殘留 | — | move_group、規劃／oracle、感知 worker 皆無；8765 無人聽 |
- 觀察（非本次造成）：move_group 關閉時 segfault（rclcpp CallbackGroup 解構），runs/ 下 22 個 run 有 21 個都有。r8d 這次從 session_stop 到 move_group 關完 14 s（r8c 約 2 s 內），原因未查；發生在最後清理，不在等待路徑上。
- 待做：RViz 等檔案即時補上（r8/rviz_live_pub.py）、執行端 v3（預先連線、失敗經常駐規劃回家）、run_r8d.sh、假手臂失敗測試。

### 7.7 本機結果（執行端與 RViz；2026-12-16）
- 取消「執行端預先連線」：real_r8_exec_v2 從啟動到第 [0] 步實測 0.25 s（3 次都是；假手臂 127.0.0.1:30003），預先連線省不了時間。
- rviz_live_pub.py（不開 rviz2，只跑發布程式，讀已完成的 r8d_sim_025008）：階段 0→1（7 個實例）→2（9 段含回家）→3（001.plan.json）依序進入。實際開 RViz 看畫面尚未測。
- 失敗回家（scratchpad/sim_r8d_exec.sh，run r8d_exsim_033545；假手臂只回報姿勢、不執行程式，假夾爪 OBJ 恆 3）：
  | 步驟 | 結果 |
  |---|---|
  | session_r8d 到 plan_ready | rc 0 |
  | exec_v3 [0] 起點檢查 | 差 0.00° |
  | [2] pick rrt 送出 | 假手臂不動 → 5 s「沒動」失敗 → stopj（注入的失敗） |
  | 測試把假手臂姿勢改成桌面上方 [-64.178,-72.172,61.549,-79.378,-90,-5.142] → Enter | 夾爪檢查通過（STA 3、POS 0） |
  | 回家請求往返 | 0.2 s，19 點，規劃時間 1.8 s（×2＝3.6 s） |
  | Enter → servoj | 送出的 URScript 起點＝[-1.120118,-1.259635,1.074239,-1.385400,-1.570796,-0.089740] rad＝注入姿勢；假手臂不動 → 再 5 s 失敗、stopj（預期） |
  | 結束 | session_stop 後 session rc 0；8765／30003／63352 無人聽 |
- 第一次執行（r8d_exsim_033353）在感知 6_sem_cluster CUDA OOM（本機 12 GB 卡），未到 plan_ready；原因未查（同流程前兩次 GPU 用量相同）。
- run_r8d.sh：只過語法檢查（bash -n、內嵌 python ast），未實際執行。

### 7.8 本機乾跑發現的兩個清理 bug（2026-12-16，已修、已驗證）
- 現象：本機乾跑 r8_20261216_050829 在 Enter #2 按 Ctrl-C 後，session（規劃程序、move_group）與 RViz 的 robot_state_publisher 都留著，下一次開跑前檢查擋下。
- bug 1（清理中途結束）：cleanup 開頭沒關 set -e；「每秒還原終端設定」的背景程序在清理時已不在 → `[ -n "$GPID" ] && kill "$GPID"` 回傳 1（&& 串列最後一個指令失敗仍會觸發 set -e）→ 清理在這行直接結束，後面關 session／RViz 都沒做。
  證據：完整副本逐行追蹤停在 `kill 272266`；最小腳本（有終端）重現；四個變體只有拿掉 set -e 走完；`kill … || echo` 印出 rc=1；cleanup 加 `set +e` 後走完。修：run_r8d.sh cleanup 開頭加 set +e。
  run_r8c.sh（3090 已跑過，不改）同樣寫法；之前 3090 Ctrl-C 後通道殘留的成因是否就是這個：待驗證假設。
- bug 2（RViz 子程序殘留）：rviz_live_inner.sh 只殺 `ros2 run` 包裝程序，真正的 robot_state_publisher 留下（本機重現：包裝被殺後子程序改掛 systemd）。docker 下容器停止會全關，本機副本才露出。修：rviz_live_inner_v2.sh（setsid 各自成群組，關整個群組並確認），送 Ctrl-C 與直接關 rviz2 兩種都測過無殘留；run_r8d.sh 改用 v2。
- 本機完整乾跑兩次在感知 6_sem_cluster CUDA OOM（12 GB 卡，感知完成時通常只剩約 370 MiB），本機無法穩定跑完整流程。

### 7.9 感知模型用完就關（e2e_session_r8e.py／run_session_r8e.sh；2026-12-16，使用者「是」）
- 改動：＝r8d，sam_all_done 後關 sam、4_mvs 後關 mvs（原本兩者留到 plan_ready 後才關）。
- 本機結果（r8e_sim_052643 對 r8d_sim_025008；同照片 r6a1、同題 direction、假 LLM 回放同一輸出）：
  | 項目 | r8d | r8e |
  |---|---|---|
  | 感知完成時 GPU（nvidia-smi 總用量／12282 MiB） | 11909（sam 5766＋mvs 4626＋main 1138） | 1778（只剩 main 1326） |
  | 6_sem_cluster（main）PyTorch 峰值 | — | peak 773 MiB、reserved 1088 MiB |
  | 關 sam／關 mvs 花的時間（在主線上） | — | 0.37 s／0.57 s |
  | 感知各步秒數 | 3a 1.444、4_mvs 4.262、6 11.052、7 6.459、9 6.757 … | 3a 1.445、4_mvs 4.244、6 11.011、7 6.437、9 6.726 …（差 < 1%） |
  | 規劃紀錄（排除計時欄位、RRT 路徑點） | — | 只剩 6 個計時欄位不同（home.t、plan_attempts wall／planning_time、convex.t）；final_plan、ids 相同 |
  | 失敗回家請求 | 往返 0.1 s、19 點 | 往返 0.11 s、19 點、ok |
  | 殘留 | 無 | 無（move_group_left False、8765 無人聽） |
- 只跑 1 次；先前 OOM 2 次／成功 2 次，1 次成功不足以證明本機永不 OOM，但感知完成時的 GPU 用量從 11909 降到 1778 MiB 是量到的。

### 7.10 本機乾跑 r8_20261216_053013 的兩個 bug（2026-12-16，已修、已單獨測）
- 本次已驗證：r8e 感知未 OOM、規劃 59 s、失敗→人工處理→回家請求、清理（set +e）走完並關 session。
- bug 3（失敗時仍在 HOME）：假手臂沒動 → 回家路徑 1 點 → seg_dev（real_r5_capture_v6.py:90）需 ≥2 點、回傳初值 1e9 → 「偏離 1000000000°」stopj。
  修：real_r8_exec_v4.py（v3 不動）回家前比目前姿勢與拍照 HOME，≤0.5° 即記 fail_home.skipped=already_at_home、不送指令。
  測：假手臂停 HOME、第 1 段失敗 → 印「已在拍照 HOME（0.000°）」；送出指令只有原本的 servo＋2 個 stopj。run_r8d.sh 與本機副本改用 v4。
- bug 4（本機副本 RViz 殘留）：非互動腳本用 & 背景啟動的程序 SIGINT 被忽略（/proc SigIgn=6 實測）→ close_viz 送 INT 無效 → 10 s 後 KILL → v2 自己的清理沒跑 → 子程序留下。
  修：本機副本 close_viz 改送 TERM（v2 的 trap 有處理 TERM）；測：同樣背景啟動、送 TERM → 1 s 內自己結束、無殘留。
  正式 run_r8d.sh 用 docker stop 關 RViz（關整個容器），不受影響、未改。
- 未測：v4 失敗在非 HOME 姿勢的路徑（與 v3 相同程式碼，v3 已於 §7.7 測過）。

### 7.11 清理加速與 Ctrl-C（2026-12-16）
- move_group 關閉：v2 送 SIGINT 後關閉途中 segfault，要 14–16 s 才結束（r8_20261216_053817：05:39:33.0 → 05:39:48.7）。
  新 run_with_move_group_range_bracket_v3.sh（task_design_20261115/，v2 不動）直接 SIGKILL 整個 launch 群組；連開關 3 次：每次正常就緒、/move_action 可見、關閉 0.07 s、無殘留；FastDDS /dev/shm 檔 67→93 後維持 93 不累積。
  e2e_session_r8f.py／run_session_r8f.sh＝r8e＋v3（r8e 已跑過不改）。session 收到 session_stop 到全關：1.1 s（原 17 s）。
- run_r8d.sh 清理：開頭印「清理中…請勿再按 Ctrl-C」；tee 改為不理 Ctrl-C（清理輸出可見且進 console.log）；寫 session_stop 後先關 RViz 再等 session；本機外層 try_r8d_local.sh trap ':' INT。
- 結果：使用者本機實按 Ctrl-C 一次（r8_20261216_055336）：立即印「清理中」，分割圖、RViz、session 依序關，殘留檢查「無」。自動化 Ctrl-C 模擬兩次都沒測到（驅動程式選錯群組／輸入提早 EOF），以使用者實按為準。

### 7.12 顯示時間（2026-12-16，使用者：實例和軌跡幾乎同時出現）
- r8_20261216_055336：shapes.json 在 +47.75 s 寫出，規劃完成 +59.33 s；分割圖 +62.4 s（run_r8d.sh 原寫在 plan_ready 之後，與 §7.3「步驟 11 後就畫」不符，是我的實作錯）。
- RViz 實例晚出現的原因未知：建訊息只要 0.07 s（7 實例、23992 三角面），排除；rviz_live_pub 無時間 log 無法核對 → 待驗證。
- 改：rviz_live_pub_v2.py（log 加時間、記每階段看到檔案／建好／第一次送出與訂閱數、RViz 第一次訂閱；#k 改 1 起算）＋rviz_live_inner_v3.sh（記 rviz2 啟動時間）；
  viz_seg_grid_v2.py --pre（不需規劃紀錄、標 #k、等檔案可讀）：run_r8d.sh 第 0 s 背景等步驟 11 → 開實例編號版；規劃完畫完整版再換掉。完整版與 v1 輸出逐位元相同；清理時正在等待的分割圖程序可一併關掉（測過）。

### 7.13 顯示時間答覆與 6_sem_cluster 加速（2026-12-16）
- 使用者問「遮罩、外殼建好後有沒有馬上顯示」：沒有。r8_20261216_060210（相對 session 開始）：SAM 遮罩 +15.1 s 建好、+52.4 s 才在分割圖出現；外殼 +16.7 s 建好、從未顯示；
  實例 +49.7 s 建好、RViz +49.9 s 送出、分割圖 +52.4 s；規劃 +59.1 s、RViz +59.6 s。（RViz 時間＝發布程式送出且有訂閱，螢幕實際繪出時間無紀錄。）
  實例只比規劃早約 10 s，是因為感知在 SAM 之後還要約 34 s，與照片一次送入無關（實機邊拍邊送，這 34 s 仍在最後一張之後）。
- 6_sem_cluster 計時（cProfile，複製輸入、刪 CLIP 甜甜圈快取；⚠ 該次未套實機內參，結果 73 實例≠session 的 124，時間占比僅供參考）：
  總 10.29 s：donut_masks 兩兩交集 4.10、讀遮罩 kept_object_masks 2.49（每視角讀兩次，donut_feats 那次結果 all_km 未用）、donut_feats 2.66（其中 CLIP 推論 0.19）、其餘約 1.0。
- 加速：wrap/w_voxel_sem_cluster_mvssurf_fast.py（原包裝與 srp/ 不動）：交集改位元打包一次算、同視角只讀一次遮罩。
  驗證（同輸入、刪快取、套實機內參照 main_worker_real；scratchpad semclu_verify.sh）：
  | 場景 | 原版 s | fast s | labels／small_mask／instances.json／build_meta（除 built）／CLIP 特徵 |
  |---|---|---|---|
  | nb3_scene9002（實機 r8_20261216_060210） | 11.01 | 7.37 | 全同（124 實例；特徵 12/12） |
  | nb1_scene9001（實機 r6a0c_r5g） | 27.37 | 15.31 | 全同（58 實例；12/12） |
  | nb3_scene0094（模擬 perc_c1） | 2.43 | 1.96 | 全同（30 實例；12/12） |
  另與三個 run 當時 session 原輸出比 labels／small_mask：全同。
- 接入：workers/main_worker_real_v3.py（＝v2，步驟 6 換 fast）、e2e_session_r8g.py／run_session_r8g.sh（＝r8f＋worker v3）；run_r8d.sh 改用 r8g。
  本機 session（r8g_sim_062810 對 r8e_sim_052643，同照片同題假 LLM）：6_sem_cluster 11.01→7.36 s、感知步驟合計 33.08→29.56 s；6_sem_cluster labels 相同、final_plan／ids 相同；回家請求 ok；無殘留。

### 7.14 本機 r8_20261216_064041（r8g，使用者實跑、Enter #2 按 Ctrl-C）
- 時間（相對 session 開始 06:40:43.95）：sam_all_done +13.88、6_sem_cluster 7.47 s（完成 +29.59）、實例遮罩 +43.81、shapes.json +43.85 → RViz 實例送出 +43.95、
  分割圖實例編號版 +46.8、規劃完成 +54.07 → RViz 軌跡 +54.24、完整分割圖 +57.07。機器時間（Enter #1→規劃印出）56 s（060210 為 60 s）。
- 清理：Ctrl-C 一次，RViz、session 關閉，殘留檢查「無」。
- bug：Ctrl-C 後沒有 report.json（053817、055336、060210、064041 都沒有）。實測 `bash -c 'set -e; trap "echo \$?" EXIT; kill -INT $$'` → EXIT 陷阱 rc=0，
  cleanup 以為成功、不呼叫 report；加 `trap 'exit 130' INT` 後 rc=130。修：run_r8d.sh 與本機副本加 `trap 'exit 130' INT; trap 'exit 143' TERM`（只過語法檢查）。

### 7.15 再加速三項：7_graph、9_merge_bbox、規劃參數檢查、SAM／MVS 背景關（2026-12-16，r8h）
- 計時（cProfile，複製 r8_20261216_064041 輸入；含 import 故比 session 長）：
  - 7_graph 9.19 s：donut_masks 4.00（兩兩交集 .sum 14134 次 3.66）、kept_object_masks 1.23（imread 527 次 1.08）、import 2.59（worker 常駐時多已載）。
  - 9_merge_bbox 7.14 s：pred_bbox_grow.run 2 次 6.78，其中 inside() 200 次 4.35（對全格 1.37M 點做 (N,3) 比較再 np.all）、長框迴圈 ahead 同型運算佔 run 本身 2.20 的大部分。
  - 規劃「選 1 題」→ load_scene 1.82 s：main 此段呼叫 screen_formal.check_mg（2 次 ros2 param get）；r8h 預熱時實測該呼叫 2.04 s。
- 改法（原程式、原包裝都不動）：wrap/fast_patches.py（donut_masks_fast；pred_bbox_grow 原文三處文字替換：Pl 欄優先、inside 與 ahead 逐欄比較，浮點比較式不變）、
  wrap/w_build_graph_mvssurf_occ_fast.py、wrap/w_merge_bbox_fast.py（先換函式再 runpy 原包裝）、workers/main_worker_real_v4.py、
  wrap/w_plan_pp_r8e.py（預熱時先 check_mg，main 呼叫回傳同一份）、e2e_session_r8h.py／run_session_r8h.sh（＝r8g＋上述＋SAM／MVS 背景執行緒關閉，plan_ready 後與 finally 先 join）。
- 單步驗證（同輸入新複製，原版／fast 各跑；比對該步全部輸出檔所有陣列與 build_meta）：
  | 場景 | 7_graph 原版 s | 7_graph fast s | 9_merge_bbox 原版 s | 9_merge_bbox fast s | 輸出 |
  |---|---|---|---|---|---|
  | nb3_scene9002（實機 r8_20261216_064041） | 6.47 | 4.03 | 6.92 | 1.86 | 陣列全同；build_meta 只差 when 時間、pair_score 路徑（複製目錄名） |
  | nb1_scene9001（實機 r6a0c_r5g） | 20.97 | 10.37 | 3.20 | 0.83 | 同上 |
  | nb3_scene0094（模擬 perc_c1） | 1.12 | 0.99 | 3.93 | 1.04 | 同上 |
  （單步驗證時 9 未套 worker 的 2 執行緒限制；兩版條件相同。）
- 本機 session（r8h_sim_070200 對 r8g_sim_062810，同照片同題假 LLM）：
  | 項目 | r8g | r8h |
  |---|---|---|
  | 6_sem_cluster s | 7.36 | 7.44 |
  | 7_graph s | 6.47 | 3.97 |
  | 9_merge_bbox s | 6.85 | 1.76 |
  | 感知步驟合計 s | 29.56 | 22.16 |
  | sam_all_done→3a 開始 s | 0.37 | 0.00 |
  | 4_mvs 完→5 開始 s | 0.56 | 0.00 |
  | plan_go→plan_ready s | 5.97 | 3.51 |
  | sam_all_done→plan_ready s | 36.51 | 25.71 |
  輸出比對 data/eval 644 檔：感知全部 npz 陣列相同；4 個 json 只差時間欄位，及規劃紀錄的 RRT 軌跡點（回家 23 vs 22 點、pick/place 段）。
  RRT 軌跡逐次不同在 r8e→r8g（只換結果相同的 6_sem_cluster）也一樣出現（回家 21 vs 23 點），屬 OMPL 隨機規劃，非本次改動；final_plan、可執行、stage 三次相同。回家請求 ok、無殘留。

### 7.16 遮罩重疊改多格編號（2026-12-16，r8i）
- 比較與驗證全文：RESULT_mask_overlap_methods_20261216.md（四種算法、本場 12 視角計時與正確性、6／7 兩步三場驗證、session 對照）。
- 新檔：wrap/fast_patches_v2.py、wrap/w_voxel_sem_cluster_mvssurf_fast2.py、wrap/w_build_graph_mvssurf_occ_fast2.py、workers/main_worker_real_v5.py、e2e_session_r8i.py／run_session_r8i.sh；run_r8d.sh 改用 r8i。
- 本機 session r8i_sim_212059 vs r8h_sim_070200：6_sem_cluster 7.44→6.79 s、7_graph 3.97→3.04 s；感知輸出全同、規劃 final_plan／可執行／stage 相同。
- ⚠ 發現 9_merge_bbox 長框已有 12-10 加速版 srp/stage5_gnn/pred_bbox_grow_fast.py（4,350 場驗證、只改迴圈）。§7.15 的逐欄比較版是在未查到它的情況下另做。
  三場比較（陣列全同；12-10 版 build_meta 多 impl="fast"）：9_merge_bbox 原版 7.59／3.51／4.25 s、逐欄版 1.86／0.83／1.04 s、12-10 版 1.01／0.62／0.57 s（nb3_scene9002／nb1_scene9001／nb3_scene0094）。

### 7.17 9_merge_bbox 改用既有 12-10 長框加速版（2026-12-16，r8j）
- 原因：§7.15 的逐欄比較版是在沒查到既有 srp/stage5_gnn/pred_bbox_grow_fast.py（12-10，4,350 場驗證）的情況下另寫的；使用者 12-16 同意改用既有版。
- 新檔：wrap/w_merge_bbox_fast2.py（把 pred_bbox_grow 換成 pred_bbox_grow_fast 後照原樣執行 w_merge_bbox.py）、workers/main_worker_real_v6.py、e2e_session_r8j.py／run_session_r8j.sh；run_r8d.sh 改用 r8j。
  wrap/w_merge_bbox_fast.py、fast_patches.patched_pred_bbox_grow 不再被流程使用（檔案保留）。
- 三場單步（§7.16 已量，同輸入新複製）：原版 7.59／3.51／4.25 s → 12-10 版 1.01／0.62／0.57 s（nb3_scene9002／nb1_scene9001／nb3_scene0094）；陣列全同，build_meta 只多 impl="fast" 與 when。
- 本機 session r8j_sim_213056 vs r8i_sim_212059：9_merge_bbox 1.88→0.80 s；感知合計 21.37→18.84 s；sam_all_done→plan_ready 25.16→22.30 s。
  （6_sem_cluster 6.79→6.23、7_graph 3.04→2.80 s 兩步程式未變，差值為逐次波動，約 0.2–0.6 s。）
  data/eval 644 檔比對：感知陣列全同；兩個長框 build_meta 只差 impl；規劃紀錄只差時間欄位與 RRT 軌跡點；final_plan／可執行／stage 相同。回家請求 ok。
- ⚠ 依賴：pred_bbox_grow_fast.py 在主 repo（/home/cho/webots_program，branch srp-merge-classifier）尚未 commit；打包到 3090 時必須帶上此檔。

### 7.18 3090 打包（2026-12-16，使用者確認清單後）
- 清單由 run_r8d.sh 起追呼叫／import（檔名搜尋＋逐檔檢查 import 與程式組出的檔名），對照已送 3090 的 8 個 tar：已送 32 檔內容未變不再送。
- r8j_arm.tar（41 檔，路徑相對 /home/cho/webots_program_arm）＋r8j_main.tar（srp/stage5_gnn/pred_bbox_grow_fast.py，相對 /home/cho/webots_program，主 repo 未 commit）；
  各附 sha256 清單；本機解到空目錄自我檢查 42 檔全對。檔內無 IP。不帶 real/gripper_socket2.py（本機只改說明裡的 IP 字樣）。
- 3090 解壓用 tar -k（既有同名檔不覆蓋、遇到即報錯），再 sha256sum -c。

### 7.19 3090 解壓結果、commit 與 push、模擬端新流程（2026-12-17～18）
- 3090 解壓（使用者貼的輸出）：tar -k 拒絕 SPEC_R8c_home_return.md（已存在）；其餘 arm 40 檔、主 repo 1 檔 sha256 全對。3090 上舊 SPEC sha 前綴 ce49d40c02f3d084＝r8c 送去的版本（未被改過）。
  已給使用者「備份舊檔→單獨解出新版→sha256sum -c 全清單」的指令；**使用者是否已執行、3090 乾跑（run_r8d.sh --from-session r6a1 --no-exec）都尚未回報**。
- commit（arm-ros2-capture）：遮罩多格編號＋基準測試＋RESULT（11 檔）；實機流程 R3b–R8 與 SPEC、MoveIt/ROS2/world（255 檔；不含 runs/、r7 的 *.tar）；拿掉 19 檔中的 IP。
- IP（使用者 12-17「ip就是一律使用指令填入」）：ursim_run.sh 讀 URSIM_IP、remote/*.sh 讀 LLM_HOST（沒給即報錯）；文件與說明字串寫變數名。
  在另一份 clone 以同規則 filter-branch 改寫 11a89aa..HEAD 共 148 commit：逐 commit git grep IP＝0、commit 訊息＝0、最終 tree 與改寫前相同（c32123d）。
  已 push origin/arm-ros2-capture（e68763c）；本機分支對齊並追蹤；改寫前歷史留 backup/arm-ros2-capture-preIP（含 IP，不可 push）。commit 編號已變（遮罩加速 a81849c→4efa9ec、實機流程 d474f8f→e9b1402）。
- 模擬端（simulation session）：多格編號逐字複製為主 repo srp/stage2_instances/mask_overlap_fast.py（檔頭來源寫 a81849c，舊編號），stkb3 前 20 場 2,995 個邊×視角與原版相同；只用在它的分析，模擬批次未換。
- 模擬端 12-18 通知新流程（空場景去背＋不重疊區域＋重訓 GNN，srp/RESULT_partition_pipeline_gnn_20261218.md，我未讀全文）。實機 session 仍走舊流程，換不換待使用者決定。
  - 空場景：所有場景共用一組（partition_masks_bg.py:36 預設 empty_scene0001；使用者 12-18 確認不用每個配置各拍）。
  - 換到實機前要處理的兩個嚴格條件（讀碼得知）：RGB 三通道最大差 > 0 即算變化、無容許值（partition_masks_bg.py:49；使用者：光線去不乾淨時再看容許值）；
    空場景與有物體場景相機位姿必須完全相同否則 raise（partition_masks_bg_gpu.py:31；實機重複到位有誤差→會觸發，待驗證假設）。
