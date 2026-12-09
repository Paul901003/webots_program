# RESULT：e2e 單次開啟試通（SPEC.md；nb3_scene0094）

## 段 1：拍照（2026-12-09）
程式：e2e_capture.py、run_capture_test.py；world llm_label_e2e_ros2.wbt；launch llm_label/ros2/e2e_webots_launch.py；相機 URDF e2e_d455_webots.urdf；評估 sup controllers/llm_label_e2e_sup。
輸出：runs/capture_test2/（captures/multi_nb3/nb3_scene0094、capture_meta.json、launch.log）。
- 手臂走 A-4 planned_paths_multi_n12_x+035.json（終點與 A-3 selected_n12 關節差 ≤0.057°）；影像取自 /camera/color/image_color（webots_ros2 把 URDF topicName 當前綴）；位姿＝FK(實測關節)×外參。
- 12 視角名與 selected_view_names(12) 完全相同；拍攝牆鐘 57.0 s（不含啟動 7 s）。
- 檢查 b（FK vs Webots 真值，同為感測器中心）：位置差 0.39–0.42 mm、角度差 0.0012–0.0028°。
- 檢查 a（vs captures_fast 同名視角）：
  - 影像平移（相位相關）全部 < 1 px；每像素最大通道差平均 4.9–5.4（相機 noise 0.01）、差 >30 的像素 0.11–0.65%。（數據取自 runs/capture_test1，同一份相機設定，只差位姿算法）
  - 相機位姿：位置差 0.19–0.92 mm、旋轉夾角 0.054–0.147°（實際執行關節 vs 舊資料規劃關節）。
- 發現並修正：舊 captures_fast 的位姿是「D455 機身節點＋(0.005,0,0)」＝proto 內 Camera 感測器位置（x＝視線方向）；第一版 FK 少這 5 mm（runs/capture_test1_nosensoroffset 保留）。已在 e2e_capture.py 補 SENSOR_OFFSET。
  ⚠ 舊程式 read_camera_pose 讀的是機身節點卻含這 5 mm，原因未查（待驗證假設：拍攝當時 proto 版本不同）；不影響本段結論（新舊影像與位姿一致）。

## 段 2：感知（2026-12-09，SPEC_stage2_perception.md）
程式：e2e_perception.py（驅動，10 步、每步 systemd-run MemoryMax=16G、可 --strace）、wrap/（6 個包裝檔，原程式不改）、e2e_score_edges.py（新寫的 GNN 打分）、compare_vs_old.py（檢查）。
GNN 權重 fold1_es（nb3_scene0094 所在折）。run 目錄結構同 repo（<run>/data/captures_fast、<run>/data/eval）。
⚠ `ulimit -v 16000000` 會讓 CUDA 初始化失敗（MobileSAMv2 報 can't allocate memory），改用 systemd-run 限實體記憶體 16G、不准 swap。

### c1（舊 captures_fast 影像跑包裝鏈；runs/perc_c1c）
| 步驟 | 與舊產物 |
|---|---|
| 1 MobileSAMv2 | 12 視角遮罩逐像素相同 |
| 2 手臂剪影 | 9 視角相同、3 視角各差 1 像素（manifest 由位姿換算，殘差 0.0011 mm） |
| 3 hull | occupancy／observed／surface 相同 |
| 4 MVS | 12 張深度逐值相同 |
| 5 修正殼 | labels／support_views 相同 |
| 6 語意分群 | labels 相同（30 群）；CLIP 甜甜圈特徵逐值相同 |
| 7 建圖 | 模型輸入欄位相同（30 節點、78 邊）；GT 衍生欄位（e_y 等）管線模式刻意不算 |
| 8 GNN 分數 | 78 邊分數字串逐字相同（＝舊 OOF；同時證實 fold 1 判定正確） |
| 9 合併→長框→清<50→重長框 | 四個產物逐陣列相同（3 實例） |
| 10 場景圖 | 除 build_meta 外相同 |
- strace：11 個子步驟開檔全在 run 目錄；舊資料區只開了 data/viewpoints（A-3 視角清單）；webots_program{,_arm}/data/{eval,captures*,labels} 0 次。
- 發現：舊 scene_manifest.json 記 D455 機身位置，view_*_pose.json 記感測器位置（沿視線前 5 mm）；舊手臂剪影用機身位置渲染。
  第一次 c1（runs/perc_c1b_manifest_sensorpos，manifest 用感測器位置）剪影每視角差 1,736–14,977 像素、修正殼 support_views 差 320 voxel（殼本身相同）。
  已改成寫機身位置以忠實重現；舊管線剪影偏 5 mm 是既有行為，未修。

### c2（段 1 新拍影像；runs/perc_c2）
| 步驟 | 新 | 舊 | 差異 |
|---|---|---|---|
| 1 遮罩數（12 視角合計） | 156 | 158 | 每視角差 0–2 個；4 視角數量相同 |
| 2 手臂剪影 | | | 每視角差 2–373 像素（el30_az135 最多） |
| 3 hull voxel | 7,984 | 8,024 | 只新有 98、只舊有 138 |
| 4 MVS 深度（全影像像素） | | | 每視角平均差 3.2–15.9 mm、中位 2.0–11.7 mm |
| 5 修正殼 voxel | 2,699 | 2,679 | 只新有 215、只舊有 195 |
| 6 語意群數 | 25 | 30 | |
| 7 圖 | 25 節點／59 邊 | 30 節點／78 邊 | |
| 8 合併邊（p>0.9） | 59/59 | 77/78 | |
| 9 最終實例 | 3 | 3 | 一對一 3D IoU 0.9648、0.9792、0.9761 |
| 10 場景圖 | 3 節點 | 3 節點 | on／前後／左右全部相同；質心差 0.9、0.3、0.3 mm |
- 差異只陳述數字；第一個不同的步驟是 1（影像本身有相機 noise 0.01，段 1 已量）。各步差異的成因未逐一驗證。

### 時間（實測牆鐘，含每步載入模型；開 strace）
c2：MobileSAMv2 10.4 s、手臂剪影 6.5 s、hull 2.5＋0.5 s、MVS 14.2 s、修正殼 0.8 s、分群 7.1 s、建圖 4.5 s、打分 3.6 s、合併長框 4.0 s、場景圖 0.8 s，合計 54.8 s。

## 第三段：第 11–16 步與單次開啟整段執行（2026-12-09，SPEC_stage3_plan_exec.md）

### c1（舊照片 runs/perc_c1c，逐步對舊輸出）
| 步 | 結果 |
|---|---|
| 11 匯出實例遮罩 | 與舊輸出相同 |
| 12 P-P 形狀與場景圖 | 相同；只有 gt_map／node_role 不同（評估欄位，管線模式寫空，符合預期） |
| 13 CLIP 名稱 | 節點、分數、衝突紀錄相同；「名詞對 0/2」是空評估欄位造成，不是挑錯 |
| 14 規劃（Qwen2.5-14B 4bit、range 0.2） | prompt_r1、第 1 輪 LLM 輸出與正式紀錄逐字相同；stage／輪數／可執行／正確／final_plan／goal_pred／ids／clip_named 全相同；gt_map_for_attribution 為 [None,None]（正式為 [2,1]，評估欄位） |
| strace | oracle 讀的是 run 內場景圖與形狀（wrapper 印出 SG/SH）；舊 data 只讀白名單：題目檔、本場 GT 世界場景圖（名詞命名）、prompt 範例相關檔 |

### c2（runs/session_c2：Webots 只開一次，新拍照片 → 感知 → 規劃 → 同場景執行 → 判定，開 strace）
| 步驟 | 秒 | 結果 |
|---|---|---|
| 0 開 Webots | 7.0 | |
| 1 擺場景（評估層）＋靜置 1.5 s | 9.7 | |
| 2 拍 12 視角 | 64.4 | 拍照前後物體位移 0.0 mm（三個物體） |
| 3 感知 1–10 | 60.8 | 每步禁讀 0 |
| 11／12／13 | 0.2／0.9／6.1 | 禁讀 0 |
| 14 規劃 | 44.3 | 1 輪、可執行、正確；prompt_r1 與 LLM 輸出和正式紀錄逐字相同；禁讀 0；move_group 已關 |
| 15 執行 | 6.2 | completed，抬起 017_orange 9.89 cm |
| 16 判定（phys_llm_v5c_report） | 1.6 | **成功**：A–B 接觸點 1、A 在 B 上、on_final=[orange, gelatin_box]、其他物體最大位移 0.0 cm |
| 合計 | 201.2 | |

- 擺場景到執行前，物體位移最大 0.006 mm。
- 新照片的實例與舊實例比對：3 對 3，IoU 0.9725／0.9783／0.9772；場景圖關係（on／前後／左右）相同；質心差 0.4／0.2／0.4 mm。中間圖不同（16 節點 27 邊，舊為 30 節點 78 邊），因為照片不同。
- 對照正式紀錄：正式規劃 1 輪且正確；正式物理成功、抬起 9.91 cm。本次分別是 1 輪正確、成功、9.89 cm。
- 執行結束後 Webots 已關、無 move_group，Qwen 通道已關。

### 過程中的兩次失敗（已修，保留目錄）
1. `runs/session_c2_fail_allowlist`：白名單規則沒接受「資料夾本身」（glob 列目錄時會開它），把兩個白名單資料夾誤判成禁讀。修法：結尾是 / 的項目同時接受資料夾本身；用兩份實際 strace 驗過，結果 0 筆禁讀，另用其他場景的路徑反向測試，仍會被擋。
2. `runs/session_c2_fail_supsocket`：拍照後只關了 socket、沒關 makefile，底層連線沒有斷，supervisor 不接執行用的新連線，60 s 逾時。修法：兩個都關。

## 第四段：照實際運作時間軸重做（2026-12-09，SPEC_stage4_runtime_flow.md）

程式：e2e_session_v2.py（主控）、workers/{sam,mvs,main}_worker.py（常駐，模型只載一次）、wait_go.sh（move_group 一開始就開，規劃等旗標）、
make_arm_masks_shared.py（共用手臂剪影正式產物 data/eval/srp_arm_masks_shared_balanced_n12：驗 4898 場 × 12 視角 md5 全同）。原程式與上一版都不改。

### 做法
- t0 同時啟動 Webots、move_group、三個常駐程序；每拍一張就複製到 captures_fast、送 SAM；12 張遮罩到齊就在另一個執行緒跑 3–13（手臂同時回原位）；做完放旗標開始規劃。
- 主計算程序每步開始前清掉專案模組（等同新程序重新 import）、環境變數照上一版該步設定、結束還原；只保留第三方函式庫和已載入的 CLIP。
  （第一次 c1 沒清 → 第 12 步 import 的 pp_bbox_build 吃到第 10 步改過的路徑，第 13 步找不到題目檔；runs/v2_c1_fail_modstate 保留。）

### c1（資料集原照片，runs/v2_c1）
第 1–10 步與正式舊輸出全部相同（hull 8024＝8024、殼 2679＝2679、30 群、30 節點 78 邊、分數相同、實例 IoU 1.0／1.0／1.0、場景圖相同）；
第 11–13 步與上一版 c1 輸出逐檔相同（第 11 步只差時間戳）；規劃 prompt_r1 與 LLM 輸出和正式紀錄逐字相同、結果相同；四個程序 strace 禁讀 0。

### c2（整段）
| 段落 | 上一版 session_c2（strace） | v2_c2b（strace） | v2_c2c（不開 strace） |
|---|---|---|---|
| 開 Webots＋擺場景 | 16.7 | 21.0（含等常駐程序同時載入） | 17.9 |
| 拍 12 視角到最後一張 | 64.4（含回原位） | 51.2 | 51.5 |
| 最後一張 → 感知 3–13 完成 | 75.3（拍完才開始） | 17.5 | 15.2 |
| 規劃（旗標 → 結束） | 44.3 | 24.0 | 18.7 |
| 執行＋判定 | 7.8 | 7.4 | 7.2 |
| 關閉 | — | 1.9 | 1.8 |
| **合計** | **201.2** | **123.1** | **112.2** |

- 結果：三輪都成功（A–B 接觸、A 在 B 上、橘子抬起 9.84／9.81 cm、其他物體 0.0 cm）；拍照前後物體位移 0.0 mm。
- 與正式舊輸出：實例 IoU 0.965–0.980、場景圖關係相同（新照片與舊照片不逐位元相同，同上一版）。
- 常駐程序載入（不開 strace）：SAM 6.0 s、MVS 7.4 s、主計算 3.5 s，都在 Webots 啟動和擺場景期間完成。
- 感知各步純計算（不開 strace，秒）：hull 0.63、表面 0.01、MVS 4.79、修正殼 0.50、分群 2.62、建圖 1.22、打分 0.54、合併長框 3.71、場景圖 0.15、11：0.02、12：0.10、13：0.53。SAM 每張 0.23–0.32 s（第一張 0.99 s），拍照期間就做完。
- move_group 啟動到就緒 5.3–6.7 s（與拍照同時）。規劃 18.7 s 的組成（不開 strace，由 log 時間戳）：規劃程式啟動到 oracle 預載完 5.1 s、範例檢查 2.8 s、LLM 生成＋軌跡檢查 8.4 s、收尾 2.3 s。
- GPU：感知結束時全卡 9.4 GB／12.3 GB（含 Webots）。
- 目前最長的是拍照本身（手臂移動 12 個視角約 51 s）。
