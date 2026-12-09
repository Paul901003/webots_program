# P-P 幾何失敗：被別的物體擋住有多少、回饋有沒有點名（2026-12-09）

> ⚠ 2026-12-09 補註：本檔統計**沒有先排除場景圖錯的題**（有不可夾紀錄的 33 題中 23 題正式歸為場景圖錯，例：目標被解析成碎片節點、「擋路物體」其實是同一物體本體）。數字不可引用；使用者決定不重做。正式歸因見 RESULT_pp_final_maxw1285.md、碎片拆分見 RESULT_sg_error_fragment.md。


- 規格：SPEC_blocker_feedback_stats.md；使用者 2026-12-09「都跑」。產生：summarize_blocker_feedback.py（2026-12-09T20:16:34）。
- 題目：P-P 正式 244 題（range0p2 238＋maxw1285 6，同 summarize_pp_final_maxw1285）；預測場景圖 occmalisBCEmpdp005p9_drop50；LLM Qwen2.5-14B。
- 「其他物體」＝O 編號且 ≠ 目標、∉ 該次請求的支撐物（supports，來自預測場景圖 on）。夾爪對其他物體留 3 cm 餘裕、對支撐物／桌子 5 mm（oracle 原規則），所以「參與」包含「在 3 cm 內」，不一定是實際相碰。

## 1. 回饋文字（A，每輪）

分母：244 題共 593 輪；幾何失敗輪 geo 117＋geo_place 69＝186。

| 類 | 回饋原因句 | 輪數 | 題數 |
|---|---|---|---|
| geo_place | no collision-free trajectory is found | 56 | 15 |
| geo | no IK solution exists for the grasping pose | 36 | 10 |
| geo | (Failed) | 35 | 12 |
| geo | no collision-free trajectory is found | 27 | 9 |
| geo | the object is wider than the gripper opening | 18 | 7 |
| geo_place | no IK solution exists for the placing pose | 12 | 3 |
| geo | no IK solution exists for the grasping pose; no collision-free trajectory is found | 1 | 1 |
| geo_place | the placing pose is in collision with object O0, O2 | 1 | 1 |

- 點名物體的回饋：1 輪（放置）；夾取 0 輪。

  - stkb3_scene0198（02d18d9188）第 1 輪：the placing pose is in collision with object O0, O2 → 下一輪第一個 pick＝obj1，下一輪失敗類別＝geo_place。

每題最後一輪結果：

| 最後一輪 | 題數 |
|---|---|
| ok | 184 |
| goal_not_reached | 18 |
| geo | 17 |
| symbolic | 13 |
| geo_place | 11 |
| format | 1 |

## 2. 夾取失敗是誰擋住（B1 讀原紀錄＋B2 重跑 lift）

- 不可夾 grasp 紀錄 61 筆（33 題）；同一題不同輪重送相同請求，去重後 **60 個不同查詢**（33 題）。
- B2：lift 失敗的 6 個查詢用同一 oracle、同 move_group 設定重跑，候選與關卡序列和原紀錄逐筆相同（一致性斷言通過），再在停下處往上 2 mm 做 MoveIt 碰撞檢查。

候選層級（去重後；一個查詢有多個候選，全部失敗才算不可夾）：

| 候選失敗類別 | 意義 | 候選數 |
|---|---|---|
| no_ik(無其他物體) | 夾取姿態 IK 無解，下降時只被目標／支撐物／桌子擋 | 74 |
| prep_no_ik(prep_by=min) | 接近起點（退 10 cm）IK 無解，退開距離沒有受物體限制＝可達性 | 36 |
| no_contact_angle(目標/支撐/桌) | 合爪碰不到目標，停下原因是目標／支撐物／桌子 | 32 |
| no_contact_angle(其他物體) | 被其他物體擋住停在高處，合爪碰不到目標 | 24 |
| too_wide | 物體比夾爪開口寬（跳過） | 20 |
| lift_collision(其他物體) | 夾起往上 2 mm 內，被夾物碰到其他物體 | 18 |
| no_ik(被其他物體抬高) | 夾取姿態 IK 無解；下降時被其他物體（3 cm 餘裕）擋住而停在較高處 | 10 |
| prep_no_ik(其他物體) | 接近起點 IK 無解，退開距離被其他物體拉長 | 6 |

查詢層級：

| 類別 | 查詢數 | 題數 |
|---|---|---|
| 每個候選都有其他物體參與 | 11 | 8 |
| 部分候選有其他物體參與 | 7 | 4 |
| 沒有其他物體參與 | 42 | 25 |

有其他物體參與的查詢明細：

| 場景 | 目標 | 題 | 各候選（類別：物體） |
|---|---|---|---|
| stkb6_scene0410 | O1 | 0d6eb1fc52 | no_ik(無其他物體)：-；no_ik(無其他物體)：-；no_ik(被其他物體抬高)：O6；no_ik(被其他物體抬高)：O6 |
| stkb6_scene0410 | O6 | 0d6eb1fc52 | no_contact_angle(其他物體)：O1；no_contact_angle(其他物體)：O1；no_contact_angle(其他物體)：O1；no_contact_angle(其他物體)：O1 |
| occb6_scene0256 | O5 | 0291a2dcf8 | no_ik(被其他物體抬高)：O3；no_ik(被其他物體抬高)：O3；prep_no_ik(prep_by=min)：-；prep_no_ik(prep_by=min)：- |
| occb6_scene0355 | O0 | 003afa90d3 | no_ik(被其他物體抬高)：O4；no_ik(被其他物體抬高)：O4；no_ik(無其他物體)：-；no_ik(無其他物體)：- |
| occb6_scene0355 | O2 | 003afa90d3 | no_ik(被其他物體抬高)：O1；no_ik(被其他物體抬高)：O1；no_ik(無其他物體)：-；no_ik(無其他物體)：- |
| occb6_scene0355 | O4 | 003afa90d3 | no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0；no_ik(無其他物體)：-；no_ik(無其他物體)：- |
| occb6_scene0355 | O0 | 003afa90d3 | no_ik(被其他物體抬高)：O4；no_ik(被其他物體抬高)：O4；no_ik(無其他物體)：-；no_ik(無其他物體)：- |
| stkb5_scene0195 | O5 | 08a3708b77 | no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0 |
| stkb3_scene0009 | O3 | 5b5926f1fd | no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0 |
| occb6_scene0291 | O1 | 024afd454f | prep_no_ik(其他物體)：O0；prep_no_ik(其他物體)：O0；lift_collision(其他物體)：O0；lift_collision(其他物體)：O0 |
| occb6_scene0291 | O1 | 024afd454f | prep_no_ik(其他物體)：O0；prep_no_ik(其他物體)：O0；lift_collision(其他物體)：O0；lift_collision(其他物體)：O0 |
| occb6_scene0291 | O1 | 024afd454f | prep_no_ik(其他物體)：O0；prep_no_ik(其他物體)：O0；lift_collision(其他物體)：O0；lift_collision(其他物體)：O0 |
| stkb5_scene0282 | O3 | 1ff87f1e2e, 52427ef01d | lift_collision(其他物體)：O5；lift_collision(其他物體)：O5；lift_collision(其他物體)：O5；lift_collision(其他物體)：O5 |
| stkb5_scene0282 | O3 | 52427ef01d | lift_collision(其他物體)：O5；lift_collision(其他物體)：O5；lift_collision(其他物體)：O5；lift_collision(其他物體)：O5 |
| stkb3_scene0198 | O3 | 8bf0b0526c | no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0 |
| stkb3_scene0198 | O3 | 8bf0b0526c | prep_no_ik(prep_by=min)：-；prep_no_ik(prep_by=min)：-；no_contact_angle(其他物體)：O2；no_contact_angle(其他物體)：O2 |
| stkb4_scene0333 | O2 | 0757a1fce9 | no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0；no_contact_angle(其他物體)：O0 |
| stkb4_scene0333 | O0 | 0757a1fce9 | lift_collision(其他物體)：O2；lift_collision(其他物體)：O2；lift_collision(其他物體)：O2；lift_collision(其他物體)：O2 |

## 3. 放置失敗（geo_place）

失敗 place 紀錄 34 筆。

| attempt 類別 | 次數 |
|---|---|
| prep_no_ik(prep_by=min) | 42 |
| no_ik(無 attempts) | 7 |
| collision(其他物體) | 1 |

（prep_no_ik 的回饋句是 "no collision-free trajectory is found"，但實際是退開 10 cm 的位置 IK 無解、沒有物體限制。）

## 4. lift 碰撞的擋路物體在哪裡（B2 碰撞對＋pp_shapes 外框，只讀）

| 場景 | 夾著的目標 | 碰到 | 碰撞深度 | 目標外框 z | 碰到的物體外框 z | 預測場景圖 on 是否含兩者關係 |
|---|---|---|---|---|---|---|
| occb6_scene0291 | O1 | O0 | 0.0 mm（相接） | 0.005–0.185 | 0.000–0.220（並排、xy 外框重疊 1.5 cm） | 否（場景圖無任何 on） |
| stkb4_scene0333 | O0 | O2 | 2 mm | 0.035–0.115 | 0.025–0.055（較低，在目標底下／旁邊） | 否（O0 on O1、O3） |
| stkb5_scene0282 | O3 | O5 | 2 mm | 0.000–0.150 | 0.000–0.030（xy 在目標外框內） | 否（O3 on O0） |

- stkb4、stkb5 兩例：碰到的物體比目標低、與目標外框重疊 2 mm，不是壓在上面的物體；「先把它移走」做不到（要先拿起目標）。
  是不是預測場景圖漏了支撐關係（O0 on O2、O3 on O5）→ **待驗證假設**（需對 GT 場景圖）。
- occb6 例：並排相接的高物體；先移走 O0 能否讓 O1 可夾 → **待驗證假設**。

## 5. 結論（只就上面數字）

- P-P 夾取失敗的回饋從未點名物體（0／117 輪 geo）；點名的機制存在（plan_check_g11.geo_feedback），但只在關卡＝collision 時填物體，P-P oracle 失敗時停在其他關卡。
- 去重後 60 個不可夾查詢中，42 個（25 題）沒有任何其他物體參與：IK 無解（可達性）、物體太寬、或只被目標／支撐物／桌子擋 → 點名擋路物體對它們沒有幫助。
- 11 個查詢（8 題）每個候選都有其他物體參與、7 個（4 題）部分候選有；這些是點名「可能」有用的上限，其中至少 2 個（stkb4、stkb5 lift）擋路物體在目標下方、移不走。
- 點名後成功率會不會提高：本統計不回答（需改回饋重跑 LLM）。
