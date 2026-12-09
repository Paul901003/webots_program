# SPEC：P-P 幾何失敗裡「被別的物體擋住」有多少、回饋有沒有點名（草稿，待使用者確認；2026-12-09）

使用者 2026-12-09：「一般論文處理這種複雜場景不是應該先移除會碰撞的物體」→ 讀完 LLM³／VeriGraph／Text2Motion（LITERATURE_NOTES.md）→「好」（做統計）。
★ 新檔；不改任何既有檢查器／oracle。

## 0. 寫規格前已查到的事實（只讀）
- 回饋規則（plan_check_g11.geo_feedback，g17 沿用）：只有 oracle summary.collision_objs 有「目標以外、非支撐物」的 O 編號時才點名
  （"the end configuration is in collision with object O_a, O_b"）。
- collision_objs 只在 grasp_llm3.summarize 由 attempt gate＝"collision" 的 objs 填入（grasp_llm3.py:150-175）。
- P-P 正式紀錄（llm_label_plan_formal_pp_bbox_mpdp005_range0p2，244 題）裡不可夾的 grasp 紀錄 65 筆（37 題）：
  cand_outcomes failed 29／no_ik 22／too_wide 20；attempt_gates no_contact_angle 15／no_path:prep_no_ik 11／no_path:cartesian_lift 7；
  **沒有任何 gate＝collision → collision_objs 全空 → 夾取失敗從未點名物體**。
- 全部 610 輪的幾何失敗回饋（194 輪）：

| 類 | 回饋 | 輪數 |
|---|---|---|
| geo_place | no collision-free trajectory is found | 57 |
| geo | (Failed)（沒有可回饋的原因） | 35 |
| geo | the object is wider than the gripper opening | 33 |
| geo | no IK solution exists for the grasping pose | 30 |
| geo | no collision-free trajectory is found | 21 |
| geo_place | no IK solution exists for the placing pose | 12 |
| geo | no IK …; the object is wider … | 3 |
| geo_place | the placing pose is in collision with object O0, O2 | 1 |
| geo | no collision-free trajectory …; the object is wider … | 1 |
| geo | no IK …; no collision-free trajectory … | 1 |

  → 只有 1 輪（放置）點名了物體。（6 題 maxw1285 重跑另計，見 §1。）

## 1. 拿什麼
- 規劃紀錄：244 題＝range0p2 238 題＋maxw1285 6 題（同 summarize_pp_final_maxw1285.py 的合併方式，import 其 SR.load）。
- 每題 rounds[].check_o（fail_kind、feedback）、oracle_llm[]（grasp／place 紀錄：target、present、moved、on、summary）。
- 場景：預測場景（pp_bbox_tag occmalisBCEmpdp005p9_drop50，同正式）。

## 2. 做什麼
A. 只讀統計（新檔 stats_blocker_feedback.py）：上表正式化（輪、題兩種分母都列）＋每題最後一輪的失敗類別；
   以及「回饋點名某物體 → 下一輪 LLM 有沒有先 pick 該物體」（目前只有 1 輪，列出即可）。
B. 誰擋住（需要重算）：對 65 筆不可夾紀錄（37 題）＋geo_place 紀錄，用同一個 P-P oracle（同場景、同 present／moved／on、同 move_group 設定 range 0.2、MAX_W 0.1285）重跑，
   另開診斷包裝（新檔 diag_blocker_oracle.py，不改 oracle）在每個失敗關卡記下「碰到的是哪個 hull」：
   - G 指墊先碰／D 兩指之間／arm_free／IK 解的碰撞檢查／路徑（prep、cartesian_lift）各關卡，記碰到的物體（目標／支撐物／其他物體 O_k／桌面／手臂自身）。
   - 一致性：重跑的 graspable 與每個 gate 計數必須和原紀錄逐筆相同，不同就停下回報（代表重跑不等於原本）。
   輸出：每筆失敗「有沒有其他物體參與」＋是哪些；彙總成「被其他物體擋住」的筆數／題數（分母 65 筆／37 題，及 geo_place 筆數）。

## 3. 時間（依據）
- A：只讀 244 個 json，數秒。
- B：65 筆原 oracle t_total 合計 135.5 s（最大 11.6 s）；加 move_group 啟動 5–7 s（e2e 量測）與診斷額外碰撞查詢（量未知，待驗證），先跑 3 筆小子集量時間再估全量。
- 跑完關 move_group（每次新開）。

## 4. 這份統計回答什麼／不回答什麼
- 回答：我們的 P-P 失敗中，有多少是「別的物體擋住」而回饋沒說；若點名，LLM 有沒有可能藉移走它解決（只能說「可能」）。
- 不回答：點名後成功率會提高多少（要改回饋重跑 LLM，屬另一個實驗；下游規劃不是研究重點，做不做由使用者決定）。

## 6. 實際執行與規格差異（2026-12-09，執行後補記）
- §0 表的 610 輪／194 輪是只讀 range0p2 根目錄（未換入 maxw1285 6 題）的口頭試算；正式數字以 RESULT_blocker_feedback.md（244 題合併，593 輪／186 輪）為準。
- §2-B 原寫「65 筆全部重跑」：讀程式碼後發現原紀錄每個候選已存 contact_by／backoff_by／prep_by（stats_blocker_feedback_b1.py 只讀判定），
  只有 cartesian_lift 沒有物體資訊 → 只重跑這些（去重 6 個查詢，diag_blocker_lift_run.py＋diag_blocker_lift_oracle.py；一致性斷言全過）。
- 執行：run_with_move_group_range.sh（LLM_RRTC_RANGE=0.2、ROS_DOMAIN_ID=60），試跑 1 個查詢確認一致後跑全部 6 個；move_group 跑完已關。
  第一次試跑 atexit 寫檔失敗（runpy 後 __file__ 不在），已改成先綁定值；該次沒有產出被使用。
