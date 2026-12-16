# SPEC_R8b：實機流程改成同時進行（拍照當下就轉換＋分割；通道、容器、模型在拍照時就開）

★ 2026-12-16 草案，等使用者確認。依據：3090 實機 r8_20261216_002114（run_r8_v3）各段秒數；使用者質疑（操作時間被計入、轉換／通道獨立、分割沒在拍照當下做、顯示被計時）。
舊檔全部不動（run_r8_v3.sh、e2e_session_r8.py、real_r6_to_pipeline_v4.py、real_r5_capture_v9.py）。

## 0. 現況（r8_20261216_002114，讀 run_r8_v3.sh／e2e_session_r8.py 確認：全部依序）
| 段 | 秒 | 問題 |
|---|---|---|
| 選單＋等 Enter #1 | 73 | 不該計時（T0＝程式啟動） |
| 拍照 13 段 | 164 | — |
| 轉換（12 張一起） | 7 | 拍完才開始；其實每張獨立（v4 迴圈 :86 逐檔） |
| 開通道＋5090 載 Qwen | 19 | 拍完才開 |
| 容器：move_group＋三個常駐模型就緒 → SAM 12 張 | 約 14 | 拍完才開；session 設計本可逐張送 SAM（:106 sam_sent） |
| 感知 3a～13（需 12 張到齊） | 44 | — |
| 規劃 | 82 | 6 輪全失敗（同色物體堆疊分不開，使用者判定，不再查）；每輪約 10 s，與本機同 |
| 顯示＋你看 | 40 | 不該計時 |

## 1. 新時間軸
| 時間點 | 同時進行 |
|---|---|
| Enter #1 之前（不計時） | 前檢、選單、印指令 |
| **Enter #1（計時開始）** | ① 拍照（capture v9，不變）② 開 Qwen 通道（背景等 READY）③ 啟動容器 session_r8b：move_group＋SAM／MVS／主計算常駐就緒後，等照片 ④ 逐張轉換程式（主機）等照片 |
| 每拍完 1 張（capture 寫完 `<view>.json` 才算完成，png 先寫） | ④ 立刻轉換這張 → 寫進 inp run → ③ 看到就送 SAM |
| 12 張都轉換完 | 轉換程式寫 real_K.json／r6_input_meta.json（同 v4 內容）；session 寫題目輸入（real_r8_task_inputs，需 12 張視角名）→ 等 SAM 12 張 → 3a～13 |
| 感知完 | 確認通道已 READY（未 READY 就等）→ 放旗標 → 規劃 |
| **規劃結果印出（計時結束）** | 關通道；開分割圖、RViz；等 Enter #2（不計時） |
| Enter #2 後 | 執行（另計時）→ 最後判定（不計時） |

預期（**估算，未驗證**）：機器時間 ≈ 拍照 164 + 最後一張轉換＋SAM 約 2 + 感知 44 + 規劃（1 輪約 20）≈ 230 s；比現在同題省約 30 s（轉換 7＋通道 19＋容器與 SAM 約 14，扣掉重疊誤差）。規劃若多輪仍照輪數加。拍照 164 s 本身不在本次範圍。

## 2. 新檔
1. `real_robot/real_r6_to_pipeline_v5.py`：＝v4 每張的處理（去畸變、位姿 Twb2、夾爪遮罩、手臂剪影），改為「監看拍照目錄，`<view>.json` 出現就處理那張」；12 張後寫 real_K／r6_input_meta（內容同 v4）。v4 的檢查（K 一致、X 與 calib、視角名、alpha=0 無黑邊）全保留；拍照失敗（capture 結束但不足 12 張）→ raise。
2. `e2e_session_r8b.py`／`run_session_r8b.sh`：＝e2e_session_r8，差別：t0 前不複製照片、不寫題目；常駐就緒後逐張等 inp run 的照片（逾時 600 s raise）→ 複製進 run → 送 SAM；12 張後寫題目輸入；放旗標前等 `<run>/llm_ready` 旗標（run_r8b 在通道 READY 時建立）。
3. `real_robot/r8/run_r8b.sh`：＝run_r8_v3，差別：Enter #1 後 ①②③④ 同時啟動（背景，各自 log）；計時 T0＝Enter #1；`machine_total_s`＝T0 到規劃印出；Enter #2 等待與顯示時間另記 `user_wait_s`，不加進總時間；任一背景程序失敗 → 送停（拍照由 capture 自己 stopj）、關其他、寫 report。

## 3. 驗證（先小後大）
1. 本機：r6a1 舊照片模擬「逐張到達」（另一程序每 13 s 複製 1 張到假拍照目錄），跑 v5 轉換＋session_r8b；比對產物與 r8_local_direction：12 張轉換後影像／位姿 sha 相同、場景圖相同、規劃結果相同。
2. 3090 乾跑（同樣用舊照片逐張複製，手臂不動）。
3. 3090 實機。

## 4. 代價／風險
- 拍照與 GPU 計算同時進行：3090 CPU／GPU 負載上升；拍照程式是即時控制手臂（servo），若被拖慢可能延遲。拍照段的軌跡偏差本來就會記錄（max_dev_deg），實機第一次跑完要比對偏差是否比 r8_20261216_002114 大。
- Qwen 在 Enter #1 就載入：若最後你在 Enter #2 前取消，5090 白載一次（約 15–19 s GPU）。
- 拍照中途失敗：容器與通道已開，要全部關掉；run_r8b 的清理要涵蓋四個背景程序。

## 5. 實作與本機驗證（2026-12-16，使用者「ok」後）
### 5.1 檔案（全新；舊檔不動）
| 檔案 | sha256 前 16 |
|---|---|
| llm_label/real_robot/real_r6_to_pipeline_v5.py | 40404457f8297232 |
| llm_label/experiments/e2e_single_session_20261209/e2e_session_r8b.py | 0072865916e79f51 |
| llm_label/experiments/e2e_single_session_20261209/run_session_r8b.sh | 3f823681eb379963 |
| llm_label/experiments/e2e_single_session_20261209/workers/main_worker_real_v2.py | 89c3b442408af543 |
| llm_label/real_robot/r8/run_r8b.sh | 4ab50999a2843ea0 |
- 規格外多一個新檔 workers/main_worker_real_v2.py：本機第 1 次模擬（r8b_sim_004440）session 啟動失敗「實機夾爪遮罩 0 張」——main_worker_real.init 在 t0 就要 12 張手臂剪影（main_worker.py:61–67 複製）。
  v2 init 只建空目錄＋預載 CLIP（其餘照抄 main_worker.py:56–80），剪影改由 session 每張到時複製。

### 5.2 逐張轉換 v5 vs v4（r6a1，每 3 s 餵 1 張）
- 48 個輸出檔清單相同；png（影像、valid、手臂剪影）逐位元組相同；pose.json 除 source.script／source.real_json（路徑）外相同；real_K.json 相同；r6_input_meta 的 K_real／K_new／Twb／Twb2／base_world／views 相同。

### 5.3 本機整條模擬 r8b_sim_004803（餵照片每 13 s、v5、通道、session_r8b 同時；direction 題同 r8_local_direction）
| 時間（自模擬開始） | 事件 |
|---|---|
| 16.0 s | Qwen READY |
| 23.0～166.1 s | 12 張逐張到達；每張到後 0.4 s 內 sam_sent |
| 165.75 s | 題目輸入寫好（inputs_ready） |
| 165.95 s | SAM 12 張完成 |
| 199.25 s | 感知 3a～13 完成、plan_go（Qwen 早已 READY，等待 0 s） |
| 232.88 s | plan_done（1 輪） |
| 235.4 s | session 結束 |
- 與依序版 r8_local_direction 比對：題目 key 416c6e152cc79b07 相同；SAM 遮罩 527 張逐位元組相同；照片＋位姿 24 檔、手臂剪影 12 張相同；實例（instances.json）、預測場景圖相同（去 build_meta）；規劃 pick(obj1)→place(obj1,black_bottle)、goal 無解、可執行相同。
- 最後一張照片 → session 結束 69 s（感知 33 s＋規劃 34 s＋關閉 2 s）。
- 未查：本次 plan r1 結果（+218.9）到 plan_done（+232.9）隔 14 s，依序版同段約 2 s（14_plan.log 未細看）。

### 5.4 待 3090 驗證
- run_r8b.sh 整支（hostname 限 3090）；拍照與 GPU 同時跑時手臂軌跡偏差（capture run.json 的 max_dev_deg）是否比 r8_20261216_002114 大。

## 6. 3090 乾跑 r8_20261216_005408（run_r8b.sh --from-session r6a1 --no-exec，direction 題）
- 時間（自 Enter #1）：Qwen READY 16 s；最後一張餵完＝2_capture_done 156 s；轉換完 157 s；session 完 221 s（最後一張後 65 s，本機模擬 69 s）。
- 錯（我的）：4_session_done 後 `kill $WPID`（READY 監看程序 16 s 時已結束）回傳非 0 → set -e 無聲退出，顯示與規劃未印。讀碼確認。
- 終端換行亂：Enter #1 後即出現（背景啟動 ssh／sudo docker／v5 之後；哪一個未查）。
- → run_r8b_v2.sh（sha 03a73c21fac4c20d）：該段 kill／grep 加 || true；Enter #1 起背景每 1 s 還原 stty，結束停止。

## 7. 3090 乾跑 r8_20261216_010029（run_r8b_v2.sh --from-session r6a1 --no-exec，direction 題）：通過
- 機器時間（Enter #1 → 規劃印出）229 s，其中餵照片（模擬拍照）約 156 s → 最後一張後約 73 s 出規劃。
- 規劃同前（pick obj1 → place black_bottle，1 輪，goal 無解，可執行）；顯示與 --no-exec 停止正常；終端輸出換行正常（stty 守護有效）。
- 對照依序版同題 3090 乾跑 r8_20261216_000906：拍照後的轉換 7＋通道 15＋session 84＝106 s → 本版約 73 s。
- 待實機：拍照與 GPU 同時跑時的手臂軌跡偏差。

## 8. 拍照每點停太久 → real_r5_capture_v10.py（使用者 12-16「好」）
- 依據（r6a1 run.json）：13 段每段實際比規劃×2 多 6.08–8.07 s；軌跡紀錄每筆間隔 0.702 s（迴圈本意 0.05 s）。讀碼：U.read_q（real_jog_urscript_v2.py:32）每次重開 30003 連線。
  每點：到位判定（連續 5 筆 < 0.1°）≈3.5 s＋拍照前後讀關節 ≈1.3 s＋sleep 0.5＋出發前讀 2 次。建連線為何慢未查。
- v10（sha 6794f412aedc4168）：＝v9，只把 U.read_q 換成常開連線背景收封包、回傳最新一筆（逾 0.5 s 未更新或斷線 → raise）；其餘照 v6。另寫 read_stream.json。
- 本機假伺服器測試（每 2 ms 送 1116 byte 封包）：20 次讀取 1.001 s（每 0.05 s）、6 軸解析正確、停送後 0.92 s 正確 raise。
- 預估（未驗證）：每點多花從 6–8 s 降到約 1.5 s，13 段省約 60 s。
- 驗證：(1) 3090 --test（HOME→2→回 HOME，不拍照）比 t_exec−t_plan_scaled 與讀取間隔；(2) 完整 13 段比 max_dev_deg；(3) 再接進 run_r8b。

### 8.1 3090 --test v10test1（HOME→2→回 HOME，不拍照）
| 段 | 實際 s | 規劃×2 s | 多出 s | max_dev_deg |
|---|---|---|---|---|
| home→2（v10） | 4.69 | 3.92 | 0.77 | 0.011 |
| home→2 反向（v10） | 4.60 | 3.92 | 0.68 | 0.018 |
| home→2（舊 v6 讀法，r6a1） | 10.53 | 3.92 | 6.61 | 0.009 |
- read_stream.json：500.3 封包/s、read_q 197 次、呼叫間隔中位 0.0504 s（舊 0.702 s）、無錯誤。
- max_dev 不可直接比：舊版每 0.7 s 才取樣一次，新版每 0.05 s；兩者都 < 0.02°（急停門檻 3°）。
- → run_r8b_v3.sh（sha 434df8bfbe707ec3）：＝run_r8b_v2，拍照改 v10。完整 13 段的偏差在下次實機一起看。

### 8.2 3090 實機 r8_20261216_012226（run_r8b_v3，capture v10 完整 13 段；膠帶已撕；name：Put the tape on the bottle.）
- 拍照 run.json t_total 85.1 s（舊讀法 r6a1：188.6 s）；13 段每段比規劃×2 多 0.40–0.97 s（舊 6.08–8.07 s）；max_dev 0.009–0.012°（全部 < 0.02°）。
- 機器時間（Enter #1 → 規劃印出）196 s（含規劃 6 輪）。
- 場景圖 4 節點（bottle、tape、obj1、obj2），無膠帶標記實例。
- 規劃 6 輪不可執行：5 輪卡 place(tape, bottle) no_path；第 5 輪 pick(bottle) 因 obj1 在 bottle 上被擋。obj1 兩次實機（010654、012226）都判在 bottle 上；成因未查（使用者未要求）。
