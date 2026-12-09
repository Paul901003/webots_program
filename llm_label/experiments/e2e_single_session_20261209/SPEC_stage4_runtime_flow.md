# SPEC_stage4_runtime_flow.md — 單次開啟流程改成「像實機一樣運作」（2026-12-09，待使用者確認）

前一版（e2e_session.py，runs/session_c2）是把離線批次腳本逐支串起來，有四個流程錯誤（使用者指出）：
1. 每步開新程序，重複載入 Python／torch／模型（例：MVS 15.7 s 中模型載入 8.66 s、推論 4.58 s，log 實測）。
2. 12 張全部拍完才切遮罩。
3. 重新渲染手臂剪影；其實 `data/eval/srp_arm_masks` 已存好共用剪影（新平衡資料集 4898 場同一視角 md5 完全相同，已驗 el30_az135、el90）。
4. move_group 等到要規劃才開。

原則：演算法不重寫、原檔不改；改的只有「什麼時候啟動、在哪個程序裡呼叫」。新檔另開，不覆蓋 e2e_session.py。

## 一、資料分類

| 資料 | 類別 | 做法 |
|---|---|---|
| 手臂剪影（12 視角） | 固定、已存好 | 直接讀 `srp_arm_masks` 的共用剪影（任一新平衡場景，啟動時斷言 12 張 md5 與 4898 場一致），不再渲染 |
| A-3 視角清單、A-4 手臂路徑、相機內參 | 固定、已存好 | 直接讀（同現行） |
| GNN 權重、CLIP、MobileSAMv2、MVS 權重 | 固定 | 啟動時載入一次，常駐 |
| MobileSAMv2 遮罩 | 每拍一張就能做 | 拍完第 i 張，馬上送 SAM 常駐程序處理；手臂同時移往下一視角 |
| hull（第 3 步） | 要 12 張遮罩到齊 | 第 12 張遮罩完成後做 |
| MVS（第 4 步） | 要 hull | 讀原程式確認：每視角用其餘 11 張當來源，深度範圍取自 hull 的 bbox（`run_mvsanywhere.py` 第 78、92 行）→ 必須在 hull 之後；解析度 r640＝480×640（第 13、37 行） |
| 第 5–13 步 | 依序接前一步 | 同一常駐程序內依序呼叫 |
| 規劃 oracle | 要場景圖（第 12 步） | 原 oracle 在 READY 前就預載場景（`ORACLE_PRELOAD`），所以只能在第 12 步之後啟動 |

## 二、執行環境（為什麼不是「一個程序」）

原程式分屬四個 Python 環境，不能放進同一個程序：

| 程序 | 環境 | 常駐內容 |
|---|---|---|
| 主控（拍照、執行） | /usr/bin/python3（ROS2 Jazzy） | ROS node、supervisor 連線 |
| SAM 常駐 | grounded_sam | MobileSAMv2（`mobilesamv2_seg.create_model`、`process_image`） |
| MVS 常駐 | ~/.venvs/mvsa | MVSAnywhere（`run_mvsanywhere.load_model`、`process_scene`） |
| 主計算常駐 | webots_visual_hull | 第 3、5–13 步模組＋CLIP＋GNN |
| 規劃 | llava（planner）＋ webots_visual_hull（oracle 子程序） | 沿用 w_plan_pp／w_oracle_pp |

常駐程序與主控之間用「一行一個 JSON 指令」溝通（同 oracle 的 READY 協定）。

## 三、時間軸

```
t=0 同時啟動：Webots ─┬─ move_group（ROS_DOMAIN_ID 60，range 0.2）
                      ├─ SAM 常駐：載模型 → READY
                      ├─ MVS 常駐：載模型 → READY
                      ├─ 主計算常駐：import＋CLIP＋GNN＋讀共用手臂剪影 → READY
                      └─ 檢查 Qwen 通道
Webots 就緒 → 擺場景（評估層）→ 靜置 1.5 s
拍照：視角1 拍 → [SAM 切視角1] ∥ 手臂移視角2 → 拍 → [SAM 切視角2] ∥ … → 視角12
第 12 張遮罩完成 → hull → 表面 → MVS（常駐）→ 修正殼 → 分群 → 建圖 → 打分 → 合併長框 → 場景圖 → 11 → 12 → 13
→ 規劃（move_group 已開；planner＋oracle 啟動、預載本場）→ 執行（同步步進）→ 判定 → 全部關閉
```

## 四、待驗證（寫程式時逐項先驗，不通過就照下列退路處理，並回報）

| 項目 | 怎麼驗 | 不通過時 |
|---|---|---|
| 各原程式能在常駐程序內以函式呼叫、重複呼叫不互相污染（模組全域常數被包裝檔改過） | 逐支讀原始碼；c1 逐步比對 | 該步保留子程序，回報 |
| 四個 GPU 程序＋Webots 同時常駐不超過 12 GB（RTX 4070 Ti） | 每個常駐程序 READY 後記錄 nvidia-smi 用量 | 改為用完釋放或串行載入，回報 |
| 拍照與 SAM 並行時，拍照結果不變 | 比對拍照位姿檢查 b 與上一版相同門檻 | 改為拍完一張等 SAM 完成再移動 |
| planner／oracle 啟動耗時 | 規劃 log 加時間戳記 | 若佔多數，另提預先啟動方案（需改 oracle 預載順序，先問） |

## 五、驗證

- **c1（舊照片）：** 用資料集原照片 captures_fast/nb3_scene0094 走新流程（拍照段跳過），第 1–14 步輸出必須與正式舊輸出逐位元相同。舊輸出本來就是用共用剪影算的，所以第 2 步改讀共用剪影後應完全一致；同時記錄 strace，讀舊 data 只准白名單，並新增共用剪影這一項。
- **c2（整段）：** 同一題 nb3_scene0094／0319632906 整段跑一次。和 runs/session_c2 比：場景圖關係、規劃結果、判定；記錄每段的「載入時間」和「計算時間」分開列。
- 不開 strace 再跑一次 c2，量 strace 拖慢多少。（前一版三次都開著 strace，沒有不開的數據。）

## 六、時間（只列已實測的計算時間，總時長跑完才知道）

| 項目 | 已實測 | 來源 |
|---|---|---|
| 拍 12 視角 | 64.4 s | session_c2 |
| MobileSAMv2 推論 | 約 23 ms／張 | 1_mobilesamv2.log |
| MVS 推論（12 視角，r640） | 4.58 s | 4_mvs.log |
| LLM 生成＋軌跡檢查 | 6.9＋2.7 s | 規劃紀錄 |
| 執行＋判定 | 6.2＋1.6 s | session_c2 |
| 其餘各步純計算時間 | 未量（只有含載入的總時間） | — |

## 七、檔案

新檔：`e2e_session_v2.py`（主控）、`workers/sam_worker.py`、`workers/mvs_worker.py`、`workers/main_worker.py`、`run_session_v2.sh`。
輸出：`runs/<新目錄>/`，結構同上一版；`session_meta.json` 每段記錄開始／結束時間戳記。
