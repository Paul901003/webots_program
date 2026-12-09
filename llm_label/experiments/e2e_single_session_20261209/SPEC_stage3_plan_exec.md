# SPEC 段 3：規劃＋執行，以及整段單次開啟（待使用者確認）

上層：SPEC.md（12-09「好」）；段 1、2 結果見 RESULT.md。題目同前：nb3_scene0094，key 0319632906（direction）。
指令：「Put the object behind the potted meat can on the gelatin box.」；A＝017_orange，B＝009_gelatin_box。

## 一、管線剩下的步驟（照正式 P-P 最終設定，程式不改，寫死路徑者走包裝檔）
| # | 步驟 | 舊程式 | 輸出（寫 <run>/data/eval/） |
|---|---|---|---|
| 11 | 每個實例由哪些遮罩組成 | srp/stage5_gnn/export_inst_masks.py | srp_instmasks_occmalisBCEmpdp005p9_drop50_nb |
| 12 | P-P 場景圖＋形狀（給 LLM 與 oracle） | task_design_20261115/pp_bbox_build.py | llm_label_pp_sg_bbox_…、llm_label_pp_shapes_bbox_… |
| 13 | CLIP 名稱對齊（指令名詞 → 預測節點） | task_design_20261115/clipnames_bbox.py | llm_label_clipnames_bbox_… |
| 14 | LLM 規劃＋軌跡檢查（最多 6 輪） | task_design_20261115/plan_formal_pp_bbox_maxw1285.py（--keys 選單題） | 規劃紀錄（含軌跡） |
| 15 | 在同一場景執行軌跡 | **新寫** e2e_execute.py：每步的動作與判定逐行照 phys_llm_v5c2_sync.py 迴圈，只拿掉「擺場景」 | 執行紀錄 |
| 16 | 成敗判定（評估層） | phys_llm_v5c_report.py（正式規則：做完、A–B 接觸、A 在 B 上） | report |

- 第 14 步用最終設定：RRTConnect range 0.2（run_with_move_group_range.sh）、oracle＝grasp_oracle_pp_bbox_rangemax_maxw1285.py（MAX_W 12.85 cm）、Qwen2.5-14B（4-bit）、greedy。
- **GT 只留在評估層**：pp_bbox_build／clipnames_bbox 會用 GT 網格算 gt_map（只供事後歸因，不給 LLM、不給檢查器）。管線模式填 None，和段 2 的建圖做法相同。
- **讀到的題目資料（明列，strace 白名單）**：
  - 題目檔 tasks.json（指令、名詞）。
  - GT 世界場景圖：規劃程式只拿它來給「指令裡提到的物體」取名稱 id，與正式 P-P 相同。實機時這部分換成指令本身的名詞。
  - 除此之外不得讀 data/eval 舊產物、captures、labels（照段 2 用 strace 斷言）。
- **最可能出問題的地方（待驗證）**：
  - oracle 是子程序，場景圖與形狀路徑寫在 grasp_oracle_pp_bbox 模組裡，要用包裝檔改。
  - 12-08 曾記錄：改變 oracle 模組的載入順序，會出現「apply：不知道場景」。
  - 包裝檔先在 c1 驗證（見三、檢查）。

## 二、單次開啟的流程（e2e_session.py，一支程式從頭到尾）
1. 開 Webots（e2e_webots_launch，ROS_DOMAIN_ID 62）。
2. 評估層擺場景（annotations），等待 1.5 s。
3. 拍 12 視角（段 1 程式）。
4. 感知 1–13 步（段 2 驅動＋本段 11–13）：Webots 開著、手臂停在 HOME。
5. 開 move_group（domain 60，只做規劃檢查，不控制 Webots）與 Qwen 通道，跑第 14 步，跑完關 move_group。
6. 第 15 步：在同一個 Webots、同一批物體上執行。用正式物理的同步步進（SyncSup manual）、力矩 0.85、TIME_SCALE 3、抬起檢查 5 cm。
7. 第 16 步判定成敗。關掉 Webots、move_group、通道；斷言沒有殘留。

- **和正式物理的差別（照實記，不修）**：正式物理是「生成物體 → 靜置 1.5 s → 執行」；這裡物體在拍照與感知期間一直留在場景（Webots 即時模式下多放約 2 分鐘），手臂拍照時沒有碰到物體（拍照前後物體位姿差會記下來）。

## 三、檢查
- **c1（包裝正確性）**：用段 2 的 c1 產物（舊影像）跑 11–14。
  - 11–13 與舊產物逐項比：instmasks、pp_sg、shapes、names。
  - 14 與正式紀錄（llm_label_plan_formal_pp_bbox_mpdp005_range0p2）比：第 1 輪 prompt 逐字、LLM 輸出逐字、可執行／正確。軌跡是 RRT 隨機，不比。
  - 這一步要用到 Qwen 通道，不開 Webots。
- **c2（整段單次開啟）**：跑完整流程一次。
  - 記錄：每步牆鐘時間、規劃輪數／計畫／可執行／正確、執行結果（做完、A 抬起 cm、成功與否）。
  - 和正式紀錄比：正式是 1 輪就正確，計畫 pick(obj1)→place(obj1, gelatin_box)，物理成功，orange 抬起 9.91 cm。
  - 拍照前後物體位移（評估層讀位姿）要列出來。
- **時間依據**：正式紀錄這題規劃 15.9 s（生成 4.9＋檢查 11.0）、物理 4.3 s。拍照 57 s、感知 54.8 s 是段 1、2 實測。move_group 啟動與 11–13 沒有實測過，跑了才知道。

## 四、需要你做的
- Qwen 通道：我用 `~/.ssh/llava_tunnel` 開（只轉 8765），遠端服務依 ~/llava_srv/model.txt 選模型。
  若遠端 model.txt 不是 Qwen/Qwen2.5-14B-Instruct，規劃程式開頭會報錯停下。到時我把要改的遠端指令列給你執行（主金鑰指令不由我跑）。
  ⚠ 3090 與本機不能同時開通道：請確認 3090 現在沒有開。

## 不做
- 換最終權重、其他場景、多輪重複；這段只為「一次開啟串完整流程」試通。
