# SPEC R6c：r6b 規劃的夾放軌跡在實機執行（草稿，待使用者確認；2026-12-14）

使用者 12-14：「是」（寫 R6c 規格）；先前：「夾東西是實體的事情」。⚠ 會動實體手臂與夾爪；所有指令你在 3090 執行。含實驗室 IP 的檔只在本機 commit、不 push。

## 0. 輸入與已知事實（附出處）
| 項目 | 內容 | 出處 |
|---|---|---|
| 規劃紀錄 | runs/r6b_real_s2/data/eval/llm_label_plan_formal_pp_bbox_e2e/nb3_scene9002/ecb0ba5ef1d63842.json；最後一輪 check_o.trajectory：pick(O2) 4 段（rrt 32 點、cartesian 7、gripper、cartesian 7）、place(O2,O1) 4 段（rrt 17、cartesian 7、gripper、cartesian 7） | SPEC_R6b §7.2 |
| 軌跡座標 | 關節角（度），以「底座朝向＝模擬」的世界規劃；實機 DH 關節角可直接用（Twb2 的朝向與模擬 A 相同，底座位置已在 oracle 換掉） | SPEC_R6b §1 |
| 起點 | 軌跡第 1 點＝模擬 HOME [0, −90, 90, −90, −90, 0] | 規劃紀錄 |
| 目前實機姿勢 | 拍照 HOME [−44.57, −98, 90, −82, −90, 0]（＋底座 360k） | planned_paths_real_f1214b.json metadata.home_deg、capture v6 |
| 兩個 HOME 差 | 底座 +44.57°、肩 +8°、腕1 −8°；構型相同（手肘正、腕2 負） | 上兩列 |
| 手臂送法 | capture v6：URScript servoj、控制器上內插、時間 ×scale（預設 2，比規劃慢一倍）；監控偏離規劃折線 > 3° stopj、5 s 沒動 stopj、逾時 300 s | real_r5_capture_v6.py:54-59,152-172（r6a1 12/12 段實測最大偏離 0.009°） |
| 底座整圈 k | 整份路徑 pan＋360k 落在 ±360° 且離目前 pan 最近 | real_r5_capture_v6.py:194-196 |
| 夾爪 | 合＝POS 255（SPE 0、FOR 50）、開＝POS 0；夾到＝OBJ 2、空合＝OBJ 3；全行程約 4.2 s | SPEC_stage5 §7（obj2_1 實測 OBJ 2、POS 73） |

## 1. 規劃的夾取高度（已用 FK 算，Twb2·fk(q)，指尖＝tool0 沿 z 0.2357 m）
| 時機 | 指尖 z（m） | 對照 |
|---|---|---|
| pick 下降終點（合爪處） | 0.031 | 綠方塊：hull z 0.013–0.198；MVS 表面最高 0.122 |
| place 下降終點（開爪處） | 0.171 | 白方塊：hull 最高 0.138；MVS 表面最高 0.118 |
- pick 從上方張開（全開 12.85 cm）下到方塊兩側、離桌 3.1 cm 合爪；hull 上方殘留不影響（指頭在方塊兩側）。
- place 依 hull 頂（0.138）放：綠方塊底在 0.171−0.031＝0.140。若白方塊真實頂面接近 MVS 的 0.118，**開爪時綠方塊離白方塊頂約 2 cm，會掉下去約 2 cm**（待驗證假設：真實頂面高度未量，MVS 表面是估計）。

## 2. 新檔
| 檔 | 做什麼 |
|---|---|
| real_robot/real_r6c_exec.py | 3090 執行。讀規劃紀錄（scp 過去的副本）→ 現場讀關節 → 選 k → 依 §3 逐段執行，每段前等 Enter；寫 runs/r6c/<session>/run.json（每段實際軌跡、夾爪 OBJ/POS、時間） |
手臂送法 import real_r5_capture_v6 的 servo_script／run_segment_servo（不複製、不改）；夾爪 import real/gripper_socket2.py（同 real_gripper_open.py）。

## 3. 執行步驟（每段送出前印出「要做什麼、起點終點關節、預估秒數」，等 Enter；Ctrl-C 取消）
| # | 動作 | 送法 | 成功條件（否則 stopj／停） |
|---|---|---|---|
| 0 | 現場讀姿勢；與拍照 HOME（＋360k）差 ≤ 2° 才繼續 | — | 否則 raise「請先回拍照 HOME」 |
| 1 | 夾爪全開（確認 OBJ 3、POS ≤ 5） | socket | — |
| 2 | 拍照 HOME → 模擬 HOME（movej，a＝v＝0.3） | URScript movej | 到位 ≤ 0.1° |
| 3 | pick：rrt 移到綠方塊上方 | servoj ×2 | 監控同 v6 |
| 4 | pick：cartesian 下降 | servoj ×2 | 同上 |
| 5 | 合爪（POS 255） | socket | **OBJ＝2（夾到）才繼續**；OBJ 3（空合）→ 開爪、停 |
| 6 | pick：cartesian 抬起 | servoj ×2 | 抬完再讀 OBJ 仍＝2，否則停（取代模擬的抬起檢查，SPEC_stage5 §3） |
| 7 | place：rrt 移到白方塊上方 | servoj ×2 | 同上；途中 OBJ 不再輪詢（待驗證：掉落只能在 8 前讀到） |
| 8 | place：cartesian 下降 | servoj ×2 | 下降前讀 OBJ＝2 |
| 9 | 開爪（POS 0） | socket | OBJ 3、POS ≤ 5 |
| 10 | place：cartesian 抬起 | servoj ×2 | — |
| 11 | 結束：停在原地，問你綠方塊有沒有在白方塊上（寫進 run.json，成敗由你判定） | — | — |
- 速度：servoj 時間 ×2（同拍照）；movej 0.3 rad/s。教導器速度滑桿維持低速。
- 回 HOME：本程式不自動回。結束後用既有 real_safe_home_v4.py --home（拍照 HOME）回去，該程式會先讀姿勢、判斷構型、每段等 Enter（SPEC_R5 用過）。

## 4. 失敗回復（任何一段失敗都先停）
1. stopj（監控觸發時已自動送）。
2. 印出目前姿勢、夾爪 OBJ／POS。
3. 問你：要不要開爪（夾著東西時你先扶住）。
4. 原路退回：把已執行的段倒著走（每段時間 T−t 反向，同 v5 --test 的做法），每段等 Enter；或你改用 real_safe_home_v4。程式不自動選。

## 5. 執行前要做（你在本機執行，指令到時給）
- scp：real_r6c_exec.py、規劃紀錄 JSON、r6_input_meta.json（Twb2，算 §1 用、寫進 run.json）到 3090。
- 場景：照 r6a1 拍照時的擺法不動（白方塊、綠方塊、黑瓶、膠帶）。物體若被動過，規劃就不適用，要重拍重跑。

## 6. 代價／風險（具體）
- 規劃的碰撞檢查只有桌面＋重建的物體（含膠帶）；實驗室其他東西（牆、設備、線）不在模型裡 → 第 2、3 段（大動作）你要目視，不對就 Ctrl-C。
- MoveIt 桌面比實機低 2.8 mm（SPEC_R6b §1）；pick 指尖離桌 3.1 cm，夠。
- place 可能讓綠方塊掉約 2 cm（§1）。
- 夾爪 FOR 50 是 R2 試過的值；綠方塊重量未知，若抬起時滑出，第 6 段會停。

## 7. 實作與離線乾跑（2026-12-14）
- real_robot/real_r6c_exec.py 已寫。乾跑（scratch r53/dry_r6c.py：read_q／send_script／夾爪全部假物件，Enter 自動）：10 步全部走完、底座整圈 +360°、6 個手臂段腳本 1–2.9 KB；
  指尖 z：pick 下降 0.0312、抬起 0.1312、place 下降 0.1713（＝§1 的 FK 計算）。未連實機，實機行為待 3090 執行。

## 8. 實機結果（2026-12-14，3090，session r6c_1）
- 使用者回報：「實機跑成功了 有確實夾取並放置綠色方塊」。
- run.json（每段時間、偏離、夾爪 OBJ/POS、user_judgement）在 3090 real_robot/runs/r6c/r6c_1/run.json，尚未取回本機；取回前本節只有使用者口述，沒有逐段數字。
- 12-15 取回 run.json（real_robot/runs/r6c/r6c_1/run.json）：ok=True、user_judgement="y"、scale 2、底座整圈 0°、15:03:36→15:05:00。

| 段 | 實際秒 | 規劃×2 秒 | 終點差° | 偏離規劃最大° | 夾爪 |
|---|---|---|---|---|---|
| open_start | — | — | — | — | POS 0 → OBJ 3、POS 3、0.052 s |
| 拍照 HOME→模擬 HOME（movej） | 9.83 | — | 0.0015 | 0.005 | — |
| pick#0 rrt（32 點） | 12.69 | 6.10 | 0.002 | 0.005 | — |
| pick#1 cartesian 下降（7 點） | 5.68 | 1.08 | 0.0019 | 0.010 | — |
| pick#2 合爪 | — | — | — | — | POS 255 → OBJ 2、POS 75、1.528 s |
| pick#3 cartesian 抬起（7 點） | 6.12 | 1.08 | 0.0016 | 0.010 | 抬起後 OBJ 2 |
| place#0 rrt（17 點） | 9.13 | 3.12 | 0.0018 | 0.005 | 下降前 OBJ 2 |
| place#1 cartesian 下降（7 點） | 6.32 | 1.16 | 0.0026 | 0.013 | 開爪前 OBJ 2 |
| place#2 開爪 | — | — | — | — | POS 0 → OBJ 3、POS 3、1.425 s |
| place#3 cartesian 抬起（7 點） | 6.14 | 1.16 | 0.0016 | 0.010 | — |
- 實際秒比規劃×2 多 3.5–6.6 s，成因未查（待驗證假設：含送出前讀姿勢、終點連續 5 次穩定判定、HOLD_N 停留；未拆解）。
