# 正式出題規格（2026-11-15 起草，2026-11-16 全部定案）

狀態：**草案，尚未確認。** 確認之前不產生任何題目，也不跑任何實驗。
- 標「定案」的是使用者在 2026-11-15 對話中已確認的內容。
- 標「建議」的是我的提議，等使用者確認。
- 標「待確認事實」的是我還沒查清楚的事。

---

## 0. 名詞

| 名詞 | 定義 |
|---|---|
| A | 題目「把 A 放到 B 上」中，要被拿起來、搬過去的物體 |
| B | A 最後要放上去的物體（底下那個） |
| 要移動的物體 | A，加上蓋在 A 或 B 上、要先拿開的物體 |
| 旁觀物 | 留在場景裡、題目不會去搬的物體 |
| N | 場景物體數（3–6） |
| 條件 | A、B 和 on 關係的組合，沿用 `llm_label/t2_tasks_g17.py:70-73` 的定義，見 §3 |
| 篩題 | 用 GT 檢查「參考解」可不可行。參考解是規則產生的一種解法 |
| G-G／P-G／P-P | 三組對照，見 §7 |

---

## 1. 物體池（定案）

**標準**：夾得起來，而且能做成實體（3D 列印後把貼圖印出來貼上去；形狀不規則的貼不上去）。

**範圍**：只考慮平衡資料集 nb、occb、stkb 用到的 59 種物體。

### 可搬（38 種）

可以當 A，也可以當要先拿開的物體。

| 類型 | 物體 |
|---|---|
| 盒子 | 003_cracker_box、004_sugar_box、008_pudding_box、009_gelatin_box、036_wood_block、061_foam_brick、077_rubiks_cube、026_sponge |
| 罐、瓶 | 002_master_chef_can、005_tomato_soup_can、007_tuna_fish_can、010_potted_meat_can、006_mustard_bottle、021_bleach_cleanser |
| 水果 | 011_banana、012_strawberry、013_apple、014_lemon、015_peach、016_pear、017_orange、018_plum |
| 球 | 054_softball、055_baseball、056_tennis_ball、057_racquetball、058_golf_ball |
| 杯 | 025_mug、065-a～065-j_cups（10 種） |

### 旁觀物（4 種）

夾不了但可以印，可以留在場景裡，題目不會搬它們：024_bowl、029_plate、053_mini_soccer_ball、071_nine_hole_peg_test。

### 排除（17 種）

| 原因 | 物體 |
|---|---|
| 形狀不規則（10） | 030_fork、031_spoon、032_knife、033_spatula、037_scissors、038_padlock、040_large_marker、043_phillips_screwdriver、044_flat_screwdriver、050_medium_clamp |
| 夾不了且形狀不規則（6） | 035_power_drill、042_adjustable_wrench、048_hammer、051_large_clamp、052_extra_large_clamp、059_chain |
| 使用者指定刪除（1） | 019_pitcher_base |

### 依據與限制

- 「夾不了」來自單物體夾取測試前的幾何檢查（`sayplan_nl_20261111/RESULT.md` §1），不是實機結果。
- 「夾得起來」來自 `grasp_phys_final.json`，每個 yaw 角度只測 1 次。是否重測見 §10。
- 不依感知表現挑物體。理由：如果因為我們的感知做不好就把某些物體拿掉，P-G、P-P 組的成功率會被灌高。

---

## 2. 場景池（定案）

規則：場景裡全部物體都必須屬於「可搬」或「旁觀物」，因為實機要把整個場景印出來。

| 組 | 對應 plan/ 場景 | N=3 | N=4 | N=5 | N=6 | 合計 |
|---|---|---|---|---|---|---|
| nb | 場景 1 分開擺放 | 193/424 | 148/424 | 107/424 | 67/424 | 515/1696 |
| occb | 場景 2 部分遮擋 | 327/410 | 298/410 | 277/410 | 255/410 | 1157/1640 |
| stkb | 堆疊 | 133/204 | 254/403 | 170/390 | 264/565 | 821/1562 |

- 數字來源：2026-11-15 對話中的計算，讀的是 `data/labels/{nb,occb,stkb}/*/*/actual/annotations.json`。
- 正式產題時，程式要重算一次，並斷言結果和這張表相同。
- 場景 3a（完全遮擋、要先移開才看得到）照 plan/ 的安排放最後，本規格不含。

---

## 3. 任務種類

### 已查到的事實

| 組 | GT relations.json 的 on | GT relations.json 的 blocks_access |
|---|---|---|
| nb | 0 | 6675 |
| occb | 0 | 12815 |
| stkb | 2562 | 33467 |

- 現行檢查器鏈（`plan_check_g17s*`、`plan_llava_g17`、`grasp_oracle_g17*`）**沒有用 blocks_access**，前置條件只看 on 和幾何。
- plan/ 的 `plan_check_schema.md` §3 把 accessible（沒有東西擋住）列為 pick 的前置條件。但同一份文件也寫明，GT 的 blocks_access 是用視覺遮擋近似的，而且是每個視角各算一份。

### 建議

- **只用 on 關係分條件，沿用現行五種條件：**
  - both_clear：A、B 上面都沒東西
  - A_covered：A 上面有東西
  - B_covered：B 上面有東西
  - A_under_B：A 在 B 底下
  - both_covered：A、B 上面都有東西
- **nb、occb 沒有 on 關係，所以只會有 both_clear。** 這兩組和 stkb 的差別在感知，也就是遮擋讓場景圖比較難建，不在計畫的步數。
- **依據：**
  - 單一目標「Put A on B」對應 SayPlan 的 Simple Planning（附錄 C）。
  - 要先拿開其他物體的題型，對應 VeriGraph 的 stacking 任務：要把其他疊先拆開（筆記見 `LITERATURE_NOTES.md`）。
- **blocks_access 不拿來分條件**，理由是現行檢查器沒有用它，而且 GT 只是視覺近似。

### blocks_access：定案不納入（2026-11-16）

- 題型和檢查器都不用 blocks_access。
- 理由：GT 是「某個視角拍過去被蓋住一部分」（`srp/stage3_graph/gt_relations.py:124`），不是「夾爪路徑被擋」。nb 場景沒有任何疊放，GT 裡卻有 6675 條。
- 它仍然是感知評估用的關係（plan/ 的 E2），不是規劃的前置條件。plan/ `plan_check_schema.md` 寫的「accessible 是 pick 的前置條件」，這次不採用。

## 3.5 給 LLM 的場景圖內容（沿用現行，2026-11-16 確認）

| 資訊 | 寫法 | 來源 |
|---|---|---|
| 物體名稱 | 節點 id，同名的加編號 | GT 名稱；P 組用 CLIP 對齊 |
| 上下 | `ontop_of(X)`、`under(X)` | GT on 關係（`gt_relations.compute_on`）；P 組用預測 |
| 前後左右 | `in_front_of`／`behind`／`left_of`／`right_of` | 兩物體質心相減，差超過 3 cm 才產生（`plan_llava_g17.py:67`） |

**前後左右的座標慣例**
- 以實作為準：前方是世界座標 +x，右邊是 −y。
- 使用者 2026-11-04 的口述是「右邊 +x、前方 +y」，和實作不同。2026-11-16 使用者決定以實作為準。

**不給 LLM 的資訊**：座標、尺寸、形狀、blocks_access、視角。

**文獻對照**（只列讀過全文的論文，筆記在 `plan_stkb3_geo_20261022/LITERATURE_NOTES.md`）

| 關係 | 文獻裡的功能 | 我們的用法 |
|---|---|---|
| on／under | 前置條件（VeriGraph）、目標與成功判斷（VeriGraph、Text2Motion、STaLM）、找物體（SayPlan 的父子節點）、更新狀態（VeriGraph） | 四種功能都有用到 |
| 前後左右 | STaLM 用來描述目標 | 只用來找物體（指令的描述方式選「方向」時）。在讀過的規劃論文裡沒有這種用法的前例 |

**限制**：對「把 A 放到 B 上（必要時先拿開上面的東西）」這種題型，這些關係在功能上是完整的。但我沒有數據證明「夠用」，G-G 組的失敗原因還沒有逐題分析。如果之後要出需要尺寸、穩定性或「放到旁邊」的題目，現在的場景圖就不夠。

---

## 4. A、B 的選法（定案 2026-11-16）

- **A**：屬於「可搬」，且 A ≠ B，且 on[A][B]=0（A 原本不在 B 上）。
- **要先拿開的物體**：屬於「可搬」。如果有任何一個要先拿開的物體不屬於可搬，這題不出。
- **B**：屬於 `STACK_BASE`（頂面和底面都平，來源 `controllers/ycb_supervisor/config.py`，是資料集生成器用網格算出來的既有規則），而且屬於可搬或旁觀物。B 通常不搬；例外是 A_under_B（B 壓在 A 上），參考解要先把 B 拿到桌上，所以這時 B 也必須是可搬（2026-11-16 更正，實作見 candidates_formal.py「參考解裡所有 pick 的物體 ∈ 可搬」）。符合的有 13 種：
  - 002_master_chef_can、003_cracker_box、004_sugar_box、005_tomato_soup_can、007_tuna_fish_can、008_pudding_box、009_gelatin_box、010_potted_meat_can
  - 026_sponge、036_wood_block、061_foam_brick、071_nine_hole_peg_test（旁觀物）、077_rubiks_cube
  - 和現行做法的差別：現行的 B 種類是「GT 裡曾經當過支撐物的物體」，共 10 種。nb、occb 沒有 on 關係，用這條規則一個 B 都選不出來。
- **A 的底面是否要平：** 不限制，A 不必屬於 `STACK_TOP`。使用者定的物體標準只有「夾得起來、可以印」。代價是：orange、softball 這類 A 放不穩，5 輪結果分別是 5/10、1/10，放不穩就照實算失敗。

---

## 5. 抽樣（定案 2026-11-16）

- **格子**：組 × 條件 × N。
  - nb：1 × 4＝4 格。
  - occb：4 格。
  - stkb：5 × 4＝20 格，扣掉 both_covered|N3 沒有候選，實際 19 格。
- **格內順序**：沿用 `t2_candidates_strat.py` 的方法，依 `sha256(f"{SEED}|{scene}|{a}|{b}")` 由小到大排。每題的位置只由它自己決定，所以之後要加題，只要從停下的地方往後接。
- **每格題數**：建議 k＝20 題（通過篩題的）。
  - 總數：nb 80、occb 80、stkb 380，共 540 題。
  - 每格候選數夠不夠 20 題，要等候選產生後才知道；不夠的格照實列出。
- **同一場景**：不限制出幾題（定案）。

---

## 6. 篩題（定案 2026-11-16）

- **只用 GT。** 用 GT 場景圖和 GT 網格，以現行 official 檢查器鏈檢查參考解：`recheck_qwen_round_official.py` 用的 `plan_check_g17s_fast_round_official`、`faithful_v5_round`、`ik_ur5e_official`。
- **報告主表**每格要列：候選數、篩了幾題、通過幾題，以及沒通過的原因分類。
- **限制**：參考解只是一種解法，參考解失敗不代表這題無解。這個限制要和結果一起寫。

---

## 7. 三組對照（定案：三層；細節建議）

| 組 | 給 LLM 的場景圖 | 夾取與碰撞檢查用的物體形狀 | 物理模擬的世界 |
|---|---|---|---|
| G-G | GT（`build_sg_stkb_world.py` 同法建 nb、occb 版） | GT 網格 | GT 網格 |
| P-G | 我們管線預測的 | GT 網格 | GT 網格 |
| P-P | 我們管線預測的 | 預測的 hull | GT 網格 |

三組用同一批題目、同一批物體。題目和篩題只依 GT。

### 待確認事實（開工前必須先處理）

1. **預測的場景圖目前不存在。**
   - 我在 data/eval 裡沒找到「預測的 on、blocks_access 加 CLIP 名稱」的場景圖目錄。
   - 預測實例版本已定案為 GNL390（§12 #7）。
2. **G-G 的 nb、occb 場景圖還沒建。** 現在只有 `llm_label_sg_stkb_world`。
3. **P-P 要寫新程式。** 夾取規則和碰撞檢查現在只吃網格，要先把 hull（voxel）轉成網格或方塊。
4. **P 組的預測物體和 GT 物體怎麼對應**（用來判定成功、對應題目中的 A、B），要沿用既有的對應式評估（找到／沒找到／過切／沒分開），不另外發明。預測裡沒找到 A 或 B 的題，照實算失敗。

---

## 8. 規劃與執行（沿用現行）

- **LLM**：Qwen，沿用現行 SayPlan 式 prompt，不再調整（[[qwen-is-the-planner]]）。
- **指令描述方式（定案 2026-11-16）**：每組基底題從適用的描述類別（name／support／direction／conj／neg）中用 hash 抽 1 類。B 一律用名稱。
- **場景圖節點名稱（定案 2026-11-16）**：三組一致，只有指令裡出現的名詞對應的節點帶名稱，其他節點用代號。P 組的名詞→節點用 CLIP 對齊（2026-10-11 做法）。
- **物理模擬**：同步版 `plan_exec_phys_sync.py`，每題跑 5 次，每次重新啟動 Webots，和 `phys_rep5_run.py` 相同。

---

## 9. 成功判定與報告（定案規則）

- **成功**：沿用 `plan_exec_phys_report.py`：做完全部步驟（completed），且 A–B 接觸點重合，且 A 的中心高於 B 的中心。
- **報告每組、每格要列：**
  - 題數
  - completed 與 success 分兩欄
  - 每題成功比例的平均
  - 5/5、0/5、不穩（1–4/5）的題數
  - 篩題排除數
- **三組之間的差＝各段造成的影響：**
  - G-G 減 P-G＝場景圖錯誤的影響。
  - P-G 減 P-P＝形狀錯誤的影響。

---

## 10. 「夾得起來」重測（已撤回，2026-11-16 定案不重測，見 §12 #6；以下為原提案，保留紀錄）

- **範圍**：可搬的 38 種物體。
- **做法**：單物體夾取測試，4 個 yaw 角度 × 5 次，共 760 次。流程同 `grasp_phys_ros2.py`，結果寫進新檔，不覆蓋舊檔。
- **門檻**：20/20 全部成功才算夾得起來。沒達到的物體從可搬移出，並在報告中列出。
- **時間**：我估 2–3 小時，沒有實測過。
- **理由**：fork 單測 3/4，在這次 5 輪重跑裡卻只成功 17/25。只測 1 次會誤判。

---

## 11. 產出與 provenance

- **目錄**：新目錄 `llm_label/experiments/task_design_20261115/`、`data/eval/llm_label_tasks_formal_*`。已存在就 raise，不覆蓋。
- **build_meta 要記錄**：物體池清單、場景池數字、SEED、每格 k、篩題程式與版本、輸入檔的 sha256。
- **先跑小子集**：每組先產 1 格、篩 5 題，確認沒問題再跑全量。

---

## 12. 決定事項（彙整，全部定案 2026-11-16）

| # | 事項 | 決定 |
|---|---|---|
| 1 | blocks_access 要不要納入題型與檢查器（§3） | 不納入 |
| 2 | B 的選法（§4） | STACK_BASE ∩（可搬∪旁觀），共 13 種 |
| 3 | 每格題數 k（§5） | 20（通過篩題的） |
| 4 | 同一場景要不要限制出題數（§5） | 不限制 |
| 5 | 指令描述方式（§8） | 每組基底題從適用的描述類別中用 hash 抽 1 類（名稱也是其中一類） |
| 6 | 「夾得起來」要不要重測（§10） | 不重測，沿用單物體測試 4/4。理由：5 輪中抬起失敗只發生在場景裡（master_chef_can 10 次、strawberry 2 次，兩者單測都是 4/4），單物體重測測不出這種情況；每題本來就跑 5 次，失敗會照實計入 |
| 7 | P 組用哪一版預測實例（§7） | GNN p=0.90（lr 3e-4），theta 1.01，oof=True。stkb 1268 場 `srp_hull_divB_t101_GNL390`，stkb common294 `srp_hull_divB_t101_GNL390X`，occb `srp_hull_divB_t101_occbGNL390`，nb `srp_hull_divB_t101_nbGNL390`，共 4898 場。已核對場景數與 meta。限制：每物體平均多 0.072 塊碎片；沒找到 stkb 129（1.7%）、occb 11、nb 2 |
| 8 | 執行順序（§7） | 先做 G-G 和篩題；P 組等預測場景圖做好 |
| 9 | 場景圖節點名稱（§3.5、§8） | 三組一致：只有指令裡出現的名詞對應的節點帶名稱（P 組用 CLIP 對齊名詞），其他節點一律用代號 |

---

## 13. 第一步執行規格：G-G 出題與篩題（2026-11-16，等使用者確認）

全部是新檔，放在本目錄；輸出到 `data/eval/llm_label_tasks_formal_*`，目錄已存在就 raise。

| 步 | 新程式 | 拿什麼 | 做什麼 | 輸出 |
|---|---|---|---|---|
| 1 | `build_sg_formal.py` | nb、occb 可用場景（515＋1157）；labels、`srp_hull_mv2_v12_am1` hull（已確認 nb 1696、occb 1640 場都有） | import `build_sg_stkb_world.run_scene`，只把 OUT_ROOT 改成新目錄，計算一行不改。stkb 沿用既有的 `llm_label_sg_stkb_world`（1562 場已建） | `data/eval/llm_label_sg_formal_world/<scene>/scene_graph.json` |
| 2 | `candidates_formal.py` | 三組可用場景圖（515／1157／821） | 規則和 `t2_candidates_strat.py` 相同，只改兩處：(a) B ∈ 13 種、A 與要先拿開的物體 ∈ 可搬；(b) 每題用 `sp_tasks_p1.describe` 列出適用的描述類別，再用 sha256(f"{SEED}\|desc\|{scene}\|{a}\|{b}") 抽 1 類。沒有任何一類適用的題不列入候選，並計數 | `llm_label_tasks_formal_cand/candidates.json`，以及每格候選數表 |
| 3 | `screen_formal.py` | 候選 | 照 §6，用 official 鏈（`plan_check_g17s_fast_round_official`＋`faithful_v5_round`＋`ik_ur5e_official`）檢查參考解。每格依 sha256 順序篩，湊滿 20 題就停 | `llm_label_tasks_formal_k20/tasks.json`，以及每格的候選數、篩題數、通過數、失敗原因 |

**一致性檢查（不符就 raise）**
- 場景數等於 §2 的數字。
- 場景圖的 build_meta.script 正確。
- 候選裡所有 A、B、要先拿開的物體都在物體池內。
- 抽到的描述用 `sp_tasks_p1.resolve` 反解，結果恰好等於 {A}。

**先跑小子集**
- 步驟 1：nb、occb 各 3 場，和 stkb 既有的檔案逐欄位比格式。
- 步驟 2：全量（純計算）。先回報每格候選數。
- 步驟 3：每組先篩 1 格的 5 題，回報後再跑全量。

**我自己加的規則（請確認）：** 沒有任何描述類別適用的題直接不出。這種情況只發生在 A 的名稱在場景中重複，而且也沒有唯一的關係描述的時候。


### 13.1 步驟 1、2 結果（2026-11-16）

- 步驟 1：nb 515＋occb 1157＝1672 場建完，exit 0、無錯誤；全部 on＝0。
- 步驟 2：候選 13384 題，逐格數字見 `logs/candidates_formal.log` 與 `candidates.json` build_meta（cell_sizes／dropped／type_counts）。
- b_name_dup 全部 0。
- A 被壓住（A_covered、A_under_B）時抽不到 direction：已驗證 A_under_B 383 題中 382 題、A_covered 759 題中 753 題，A 的每個方位關係都被壓在 A 上的物體共用，所以方位描述無法唯一指到 A。

---

## 14. 步驟 3 執行規格：篩題（2026-11-16，等使用者確認）

**問題**：official oracle 鏈的場景圖根目錄寫死為 `llm_label_sg_stkb_world`（`exec/grasp_oracle_g17h_lazy_sgw.py:15`）。nb、occb 的場景圖在 `llm_label_sg_formal_world`。

**已查到的事實（讀程式）**
- oracle 讀場景只經過 `GG3.load_scene`，它在呼叫時才讀 `S1.SG_ROOT`。場景圖由 `PCP.load_sg` 讀，網格由 `faithful.scene_meshes` 讀，網格擺位來自 `labels/.../actual/annotations.json`，所以 nb、occb 也讀得到。
- box 版在 import 時就依 `ORACLE_PRELOAD` 把全部場景 `load_scene` 一次，之後只查表；runtime 其他呼叫（home_check、O17c）都走這張表。
- `load_scene_checked` 只斷言 `build_meta.script == build_sg_stkb_world.py`。formal 場景圖的 script 也是這個值，因為計算相同；另外有 wrapper 欄位。

**新檔（原檔不動）**
1. `llm_label/exec/grasp_oracle_formal.py`
   - 先 import `grasp_oracle_g17h_lazy_mm2_sgw`，接著把 `GG3.load_scene` 包一層：依場景前綴 nb／occb→formal、stkb→stkb，設定 `S1.SG_ROOT` 後呼叫原函式。
   - 再斷言讀到的檔 `build_meta.wrapper` 正確：formal 要有 wrapper，stkb 要沒有。
   - 之後才 import `grasp_oracle_g17h_lazy_mm2_sgw_fast_round_official`，讓預載走包好的函式。
   - main 和 official 相同。
   - 規則、碰撞、IK 一行不改。
2. `screen_formal.py`
   - 流程同 `recheck_qwen_round_official.py`：每題 reset → home_check（不符就記 `home_violates_margin`）→ `SN.sp_check`。
   - 計畫＝候選的 `ref_plan`，goals＝[(a, b)]。
   - checker 端的場景圖也依前綴讀。
   - `PC.OracleProc(oracle_path=grasp_oracle_formal.py)`。
   - 每格依 key 順序篩，湊滿 20 題 correct 就停；全部試完不夠 20 就照實列。
   - 每題的結果都寫入；輸出 `data/eval/llm_label_tasks_formal_k20/tasks.json`，已存在 raise；中斷時 finally 寫出已完成部分，並標 complete=False。

**前置**：move_group＝`llm_label/moveit/planning_camfix_nodup_validate_lvsf_totg_launch.py`（LLM_LVSF=3.6e-4、LLM_TOTG_PATH_TOL=0.01），啟動後讀回參數斷言，和 official 相同。

**檢查**
- 對照組：用新 oracle 跑 stkb 舊 358 題中的 5 題，`correct` 和 fail_kind 要和 `recheck_qwen_round_official` 既有結果相同。
- 再各篩 nb、occb、stkb 1 格的 5 題。
- 回報後再跑全量。

### 14.1 步驟 3 結果（2026-11-16）

- **對照**（`control_runs/control5.json`）：新 oracle 對 stkb 舊題 5/5 相同。這 5 題舊結果都是通過，失敗題沒比到。
- **篩題**
  - 執行紀錄：run01_subset（3 格 × 5）、run02（每格一次、最多 60 題）、run03（occb N5、N6 從第 61 名補篩）。
  - 共篩 972 題，取 540 題（27 格 × 20）。
  - 逐格數字見 `logs/assemble_formal.log` 與 tasks.json 的 build_meta.cell_stats。
- **輸出**：`data/eval/llm_label_tasks_formal_k20/tasks.json`（assemble_formal.py）。
- **描述類別**：name 273、support 77、direction 65、conj 34、neg 91。
- **篩題偏差**：各物體當 A／B 的通過率差異大，例如 A=pear 1/11、A=gelatin_box 44/58。逐物體表見 `logs/screen_per_object.tsv`。成因未驗證。

---

## 15. G-G 規劃＋物理模擬執行規格（2026-11-16，使用者確認；settle check 不補做）

全部開新檔，原檔不動。

| 項 | 拿什麼 | 做什麼 |
|---|---|---|
| 題目 | `data/eval/llm_label_tasks_formal_k20/tasks.json`，540 題、431 場 | 範例場景 stkb3_scene0021 不在其中（已確認） |
| 場景圖文字（§12 #9） | `sp_names_formal.py`（新） | 指令裡出現的物體帶名稱 id，規則同 `sp_names.ids`。帶名稱的是 B、描述裡的錨點，以及描述類型為 name 時的 A。其他節點用代號 `obj1`、`obj2`…，依 O 編號順序編號。關係內容和 `sp_names.sg_text` 相同，只換 id。範例場景也用同一規則。 |
| 規劃 | `plan_formal_gg.py`（新），邏輯照 `plan_llava_sp_v3_lm.py` | HEADER、範例、迭代（最多 6 輪、trace 5＋1）、解碼（greedy、800 tokens）、Qwen2.5-14B-Instruct 4bit 全部不變。 |
| 規劃的檢查器 | official 鏈（`plan_check_g17s_fast_round_official`＋`grasp_oracle_formal`） | 和篩題用同一套。舊 358 題是先用 fast 版跑迴圈，事後才用 official 重檢；這次直接用 official，事後就不用再重檢。 |
| 生成伺服器 | 遠端 RTX 5090，經 `llava_tunnel` 連 127.0.0.1:8765 | 遠端啟動指令要由使用者執行，我先把指令列出來 |
| 物理模擬 | `phys_formal_sync.py`（新），流程照 `plan_exec_phys_sync.py`＋`plan_exec_phys.py` | 只跑規劃 correct 的題，軌跡用規劃最後一輪 official 檢查的 trajectory。annotations 和場景圖依組別讀對應目錄。碰撞體照 `collision_select.json`，其餘用原碰撞體。每題 5 輪，每輪重開 Webots（同 `phys_rep5_run.py`）。 |
| 成功判定 | `plan_exec_phys_report.py` 規則 | completed，且 A–B 接觸點重合，且 A 中心高於 B。分母一律 540，規劃失敗的題算失敗。 |

**已知差異或限制**
- `scene_settle_check.json` 只有舊 171 場，nb、occb 和新的 stkb 場景都沒有「放上去後物體有沒有自己移動」的紀錄。這個欄位只用來分組比較，不影響成敗判定。新程式把它記為 None。要不要補做 settle check，由你決定，我不自己加。
- 和舊 358 題的成功率不可直接比較，原因有二：(1) 名稱改用代號後，同一場景同一題的 prompt 文字也不同；(2) 題目本身不同（舊 171 場 358 題，新 431 場 540 題）。

**先跑小子集**
- 規劃：每組各取 1 格的前 3 題，共 9 題。印出完整 prompt 給你看格式。
- 物理：上面 9 題中 correct 的題各跑 1 輪。
- 回報後再跑全量。

---

## 16. 預測場景圖（P 組輸入）建置與評估規格（2026-11-17 改版，使用者確認含 on 算法）

使用者 2026-11-16：on 用預測實例的幾何算，不另訓關係 GNN。
2026-11-17 改版依據：主 repo session（clip-hull-mean-topk-eval）轉達的使用者決定。各項要使用者在本 session 確認後才開工。
全部開新檔，原檔不動。

### 16.0 本版決定（轉達，待本 session 確認）
| # | 項 | 內容 |
|---|---|---|
| 1 | 負責 | 本 session 做 §16；主 repo session 不另做 |
| 2 | 範圍 | 建置和關係評估跑平衡資料集全部 4898 場（nb 1696、occb 1640、stkb 1562）；540 題的 431 場另列成子集 |
| 3 | 預測↔GT 對應 | 用 match_eval_v2 的 obj(k)，不用 rel_recall 的 3D IoU Hungarian（解決 §7.4 與舊 §16.3 的矛盾） |
| 4 | 名詞對應 | CLIP 名稱另外評（16.4）；關係評估不經名詞對應 |
| 5 | 過切碎片 | 保留成節點；碎片身上的預測關係算 FP，計入 precision |
| 6 | on 算法 | a1_rule.entity_geom＋rule_on（**列為待確認**） |

### 16.1 來源與一致性斷言（已核對的標「已核」）
- 預測實例 GNL390：stkb → `srp_hull_divB_t101_GNL390`（1268 場，評估分母）＋`_GNL390X`（294 場開發集，`srp/nk_lowel/scenes_common294.txt`；
  上游語意分群參數在這些場上調過，**結果分開列**）；nb → `_nbGNL390`（1696）；occb → `_occbGNL390`（1640）。每場恰在一個目錄（已核，4898 場）。
- instances.npz 的 labels、grid_min、voxel_size 要與 `srp_hull_mv2_v12_am1/<scene>/hull.npz` 相同，不符 raise。
- vis_index：`srp_hull_mv2_v12_am1/<scene>/vis_index_12v_v2.npz`，4898 場都有（已核）。
- GT 名稱：vis_index 的 obj_names 和 GT 場景圖節點名稱集合要相同，不符 raise（抽 2 場已核相同）。
- GEX（skillet_lid、windex_bottle、colored_wood_blocks、dice）：依 match_eval_v2 照常排除；平衡資料集實際 0 個（主 repo session 回報，建置時再斷言）。

### 16.2 建預測場景圖 `build_sg_pred.py`（新）→ `data/eval/llm_label_sg_pred_gnl390/<scene>/scene_graph.json`，4898 場
- 節點＝labels 中有體素的每個實例（含過切碎片），依 label 編號排序並給 O 編號，不帶名稱。
- 質心＝實例全部佔據體素中心平均，四捨五入到 0.1 mm（同 GT 版存法）。
- on（**待確認**）：`a1_rule.entity_geom`＋`rule_on`。作用在實例全部佔據體素中心。
  三條件：(1) X 底 − Y 頂在 −1.5～3 cm 之間；(2) 兩者 xy 外框交集 ≥ X 外框面積 30%；(3) X 質心 z 高於 Y。
  與 GT 的 `gt_relations.compute_on` 條件和參數相同，只是點集換成實例體素。
- 前後左右：照 `build_sg_stkb_world.py`（前＝世界 +x、右＝世界 −y、質心差死區 0.03 m）。
  注意 `rel_recall.dir_triples` 的 right 是 +y，和場景圖相反；本規格一律用場景圖慣例。
- blocks_access 不算（§12 #1）。
- 格式只填 `plan_llava_g17.sg_json` 會讀的 nodes、on、centroid_m；開工前用 GT 版逐欄核對。

### 16.3 GT 場景圖補齊
- 現有 GT 場景圖：`llm_label_sg_stkb_world` 1562 場、`llm_label_sg_formal_world` 1672 場（只有正式物體池內的 nb/occb）。nb/occb 另 1664 場沒有。
- 做法：用同一支 `build_sg_stkb_world.run_scene`（同 build_sg_formal.py 的包法）建到新目錄 `llm_label_sg_gt_balanced_world`，涵蓋全部 4898 場。
- 一致性斷言：和既有兩個目錄重疊的 3234 場，on、front_back、left_right 必須逐格相同，不符 raise。

### 16.4 預測↔GT 對應（照 `match_eval_v2.scene_stats`，不改判定）
- 每個實例 k 投影回 12 視角，只取 z-buffer 可見部分 pm[k,v]，與各 GT modal 遮罩算 2D IoU。
  obj(k)＝12 視角 IoU 加總最大的 GT 物體；多對一，不設 IoU 下限。用 vis_index 純加總算出。
- 同一 GT 物體對到多群：voxel 最多的那群是代表群，其餘是過切碎片。沒有任何群對到的 GT 物體算沒找到。
- 一致性斷言：逐場重算的 n_found／n_miss／n_extra 要等於主 repo `srp/stage2_instances/match_eval_v2_<root>_perscene.csv`，不符 raise。
- 兩個邊界照實列數量，不改算法：
  (a) scene_stats 只看有表面體素的實例；沒有表面體素的實例沒有 obj(k)，在本評估裡當沒配到，身上的關係全算 FP。
  (b) IoU 加總全為 0 的實例，argmax 會落到第一個 GT 物體；照原算法處理，另列個數。

### 16.5 關係評估 `eval_sg_pred.py`（新）
- 預測三元組（關係類型、主體 k1、受體 k2）：k1、k2 都是代表群時，換成 (類型, obj(k1), obj(k2)) 和 GT 比；任一端是碎片或沒配到，該條算 FP。
- GT 三元組：16.3 的 GT 場景圖（on 和前後左右）。
- 每種關係（on、前後、左右）各列：GT 數、預測數、TP、FP（拆成「代表群之間」和「涉及碎片或沒配到」兩欄）、
  recall＝TP／GT 數、precision＝TP／預測數、F1、recall｜雙方都找到（分母＝兩端 GT 物體都找到的 GT 三元組數）。
- 分表：nb、occb、stkb（GNL390 1268 場）、stkb（GNL390X 294 場開發集），各再依物體數 N3–N6 分列；另列 540 題的 431 場子集。
- 上游上限：沒找到的物體在場景圖裡沒有節點。主 repo 回報 p=0.90 合計找到率 99.4%（`RESULT_merge_ladder5_full.md`），本評估會重算並在表中列沒找到數。

### 16.6 名稱對齊（CLIP，只在 540 題的 431 場）
- 做法照 2026-10-11 GT 版（`prep_gt_node_views.py` → `node_clip_feats.py` → `ground_target.py`）：
  每節點依遮罩面積取前 5 張裁切（margin 0.1、336、灰底 128），算 CLIP ViT-B-32 openai 影像特徵，平均再正規化；
  名詞文字 `a photo of a {noun}`；cosine 取最高者。
- 唯一差別：節點遮罩＝該實例在 instances.json 記的 SAM 遮罩（`mobilesamv2_fast`），同一視角多張取聯集。特徵從影像重算，不讀快取。
- 每題要對齊的名詞＝§12 #9 帶名稱的節點（B、錨點、name 型的 A）。兩個名詞取到同一節點時，用 Hungarian 一對一（我加的規則，撞到的題數另列）。
- 判對：名詞對到的節點＝該 GT 物體在 16.4 下的代表群。GT 物體沒找到的算錯。分母＝540 題中要對齊的名詞總數。

### 16.7 先跑小子集
- nb、occb、stkb（GNL390）、stkb（GNL390X）各 3 場。逐條印出：節點對 GT、obj(k) 與代表群／碎片、
  on 和方向三元組 TP／FP／FN、16.4 斷言結果；名稱對齊挑 431 場中的 3 場。回報後再跑全部。

### 16.8 不在本規格內
- P-G 規劃與物理模擬，另寫規格。

### 16.9 on 規則改版（2026-11-17，使用者確認）
- 子集發現（12 條兩端都找到的 GT on，只判對 1 條）：a1_rule.rule_on 的「最低點−最高點介於 −1.5～3 cm」被預測實例四周多長的體素破壞；
  外框矩形與 −1.5／3 cm、30% 皆無文件依據（使用者：不合理）。
- 新規則（使用者定）：X 在 Y 上 ⟺ (1) X 質心 z > Y 質心 z，且 (2) 兩者 xy 投影（實際體素：該 xy 任一高度有體素）重疊 > 0 個格子。
  限制：沒有接觸條件，三層疊會多出 A on C；GT stkb 1562 場三層疊 0 場（已核）。門檻先用 >0，實測誤判後再議。
- 實測：`on_rule_v2.py`（新）。GT 端：GT 實心佔據（eval_mesh.solid_mesh_occ，use_cache=False，hull 網格）套新規則，4898 場與 relations.json 的 on 逐條比；
  預測端：子集 12 場，對照 GT on（obj(k) 代表群）列 TP／FN／FP。a1_rule.py、gt_relations.py 不動。
- 2026-11-17 使用者決定加上接觸條件 → `on_rule_v3.py`（新）：X 在 Y 上 ⟺ (1) 質心 z 較高；(2) xy 投影交集 > 0 格；
  (3) 接觸＝X、Y 有任一對體素共面相鄰（6 鄰接）或重疊。GT 端 4898 場用 v3 重跑比對；on_rule_v2 的全量結果保留作對照。
- 2026-11-17 v3 GT 端全量結果（4898 場，`on_v2_runs/v3_gt_all.jsonl` 1557 場＋`v3_gt_resume_c00–c33.jsonl` 3341 場，合併清單 `on_v2_runs/v3_gt_merged_diff.txt`）：
  stkb／stkbX 1562 場與 relations.json 完全一致（2562＝2562），少判 0；nb 多判 4 條、occb 多判 31 條，共 35 條（使用者目視：只是相鄰物體質心高度不同）。
- v4（`on_rule_v4.py`，新）：接觸改為「X 有體素正下方一格為 Y 體素」。35 場剩 17 條多判（`on_v2_runs/v4_gt_diff35.jsonl`）；stkb 雜湊 100 場 178＝178（`v4_gt_stkb100.jsonl`）。未跑全量。
- **GT on 改取放置紀錄（使用者 2026-11-17 確認），不再用任何幾何規則判定**：
  - stkb：`data/scene_plans/stkb_scene_plan.json` 每場 `pairs`（[底, 頂]）→ on(頂, 底)；nb／occb：生成器（`srp/scene_gen/gen_nb_balanced.py`、`gen_relation_balanced.py`）
    只把物體放在桌面靜止高度、不設計堆疊 → on 為空。
  - 已核：stkb 1562 場放置 pairs 與 relations.json 的 on 逐條相同（2562＝2562，0 場不同），故現行 GT 場景圖（on 取 relations.json 原樣）不需改。
  - 已核：v3 多判 35 條中「在上」物體靜置後 z（actual/annotations.json）皆＝其桌面靜止高度（差 ≤ 約 2 mm），即都坐在桌面上 → 35 條皆非 on。
- 幾何 on 規則只用於預測端。檢驗用：GT 物體實心佔據上 35 條反例（v3 全錯、v4 錯 17）＋ stkb 2562 條正例。預測端規則待重新設計（另寫規格）。
- **預測端 on 規則定案（使用者 2026-11-17 確認）＝填實心＋v5**：
  - v5（`on_rule_v5.py`，流程 `on_flow.py`，規則當參數傳入）：X 在 Y 上 ⟺ (1) X 質心 z > Y 質心 z；(2) X 質心的 xy 格位落在 Y 的 xy 投影內；
    (3) X 有體素正下方一格是 Y 的體素。無任何公分／格數／比例門檻。（使用者否決「是否碰桌面」作為條件。）
  - GT 實心佔據上：35 條反例場 0 多判（`on_v2_runs/v5_gt_diff35.jsonl`）；stkb 雜湊 100 場 178＝178、0 漏 0 多（`v5_gt_stkb100.jsonl`）。
  - 預測實例直接套 v5：12 場子集 TP 0（`v5_pred_subset12.jsonl`）。已驗原因：實例只有 hull 表面有標籤，12 條兩端都找到的 on 中條件 (2) 成立 0 條
    （X 質心那一柱 hull 佔據 14–56 格、有標籤僅 1 格），條件 (1)(3) 12 條皆成立。
  - 填實心（`on_rule_v5_solid.py`，抄 `fill_solid.fill`：hull 佔據內無標籤體素繼承最近有標籤體素）後：GT on 14、TP 11、FN 3（2 條端點沒找到、
    1 條接到碎片）、FP 13（12 條同物體碎片互疊、1 條正確關係但接到碎片；0 條為不同物體並排）（`v5solid_pred_subset12.jsonl`）。
- §16.2 改版 `build_sg_pred_v5.py` → `data/eval/llm_label_sg_pred_gnl390_v5/`：on＝填實心＋v5；節點質心改用填實心後體素（GT 版為實心 mesh 佔據質心，取同一種表示）；
  其餘同 §16.2。`build_sg_pred.py` 與舊目錄 `llm_label_sg_pred_gnl390`（12 場，舊 on 規則）保留不用。
- §16.5 `eval_sg_pred.py` 已實作；GT on 斷言＝放置紀錄。子集 12 場結果：`eval_sg_pred_runs/v5_subset12.jsonl`、`v5_subset12_summary.json`。
- 前後左右死區 3 cm（DIR_THR = 0.03 m）：來源 `srp/stage3_graph/GT_RELATIONS_SPEC.md` §3，只寫「死區去雜訊」，**無文獻或數據依據，沿用既有設定**（使用者 2026-11-17：先維持）。
  GT 場景圖、預測場景圖、540 題出題皆用同值。全量評估後補看：前後左右的錯誤有多少落在 3 cm 邊界附近，再決定是否調整。
- 節點質心表示（填實心 vs 只用表面）：12 場子集兩版前後左右 348 格中 18 格不同（10 格在 stkb4_scene0310），質心 xy 最大移動 5.3–26.0 mm；哪版較接近 GT 未比，全量後補比。
- **預測端 on 規則改定為 v6a（使用者 2026-11-17 確認，取代上面的「填實心＋v5」）**：`on_rule_v6a.py`（規則函式在 `on_rule_v6.py` 的 on_v6a）。
  - X 在 Y 上 ⟺ (1) X 質心 z > Y 質心 z；(2) X 質心的 xy 格位落在 Y 的軸對齊外框內（Y 體素在 x、y 的最小～最大索引）；(3) X 有體素正下方一格是 Y 的體素。
    預測實例先以 `on_rule_v5_solid.fill` 填實心（三維最近表面）。無公分／比例門檻。
  - 條件 (2) 出處：SceneVerse（Jia et al., ECCV 2024）官方程式 `preprocess/ssg/relationships/support.py` 第 34–37 行（物體中心在支撐物底面矩形內），
    矩形定義 `ssg_data/script/ObjNode.py` 第 23–37 行。已讀：論文 §3.3–3.5、補充 A.2、Algorithm 1 與 ssg 目錄程式（非全文逐頁）。
    SceneVerse 的規則用於室內房間級掃描的真值實例→產生語言描述；論文未報告關係正確率；程式內 20%／80%／0.05 等數字論文未載。
  - 未採用的 SceneVerse 條件：支撐物底面積須較大（第 17 行，與本資料集堆疊設計衝突）；第 27 行懸空判斷（幾何意義不明）；20%／80% 高度比例；
    多重支撐只留最高者（第 50–61 行；實測 v6 全量判對 2275、漏判 287，比 v6a 少判對 137 條，`on_v2_runs/v6_pred_all.jsonl`）。
  - GT 實心佔據：35 條並排反例 0 多判（`v6a_gt_diff35.jsonl`）；stkb 雜湊 100 場 178＝178（`v6a_gt_stkb100.jsonl`）。
  - 全量 4898 場（GT on 2562＝放置紀錄；`v6a_pred_all.jsonl`）：判對 2412、漏判 150（端點沒找到 129、兩端都找到 21）、多判 1392
    （同物體碎片互疊 985、關係正確但接到碎片 331、不同物體涉及碎片 68、方向相反涉及碎片 4、代表群之間 4）；recall 0.941、precision 0.634、
    recall｜兩端都找到 0.991；只算代表群之間 precision 2412／2416＝0.998；有多判 846 場。
    對照 v5（`v5solid_pred_all.jsonl`）：判對 2352、漏判 210、多判 958、recall 0.918、precision 0.711。
  - 負面結果：逐層填實心（`on_rule_v5_layer.py`，`v5layer_pred_all.jsonl`）判對 2373、多判 2046，代表群之間多判 960（nb 355、occb 491），不採用。
  - 已建的 `llm_label_sg_pred_gnl390_v5`（4898 場，on＝v5）保留不用；v6a 版預測場景圖待方向規則定案後一併重建。
- **前後左右改 SceneVerse 式（使用者 2026-11-17 確認，取代 3 cm 死區）**：`sg_dir_sv.py`。
  (1) 只在桌面層物體之間給方向（桌面層＝不是任何 on(X,·) 的 X）；(2) 每對只給一個方向：|dx|≥|dy| 給前後、否則給左右，無公分門檻；|dx|＝|dy| 歸前後（自訂）。
  出處：SceneVerse 補充 A.2 Algorithm 1＋`proximity.py` 第 5–44 行。不採用：底面角落重疊→close to／under（論文未載；單向檢查；under 經
  `ssg_utils.generate_relation` 與 `dictionary.under_express=['above']` 實寫成雙向 above，互相矛盾）、幾點鐘與遠近、相機角度旋轉。
  前述「3 cm 先維持」作廢。
- GT 場景圖 v2 `build_sg_gt_v2.py` → `data/eval/llm_label_sg_gt_v2/`（on＝放置紀錄、方向＝sg_dir_sv、質心＝實心 mesh 佔據）；
  預測場景圖 `build_sg_pred_v6a.py` → `data/eval/llm_label_sg_pred_gnl390_v6a/`（on＝v6a、方向＝sg_dir_sv，桌面層＝非任何預測 on 的上方者）。
  `eval_sg_pred.py` 加 `--gt-root`。12 場子集：`eval_sg_pred_runs/v6a_sv_subset12_summary.json`。
- 對 540 題的影響（以舊 GT 場景圖質心＋放置紀錄 on 套新方向規則，逐題反解是否仍唯一指到 A）：name 273／273、support 77／77 仍成立；
  direction 21／65、conj 10／34、neg 12／91 仍成立；共 147 題不成立 → 需用 v2 GT 場景圖重新出題、篩題（§13、§14 流程）。

#### 16.9.x 全量結果：GT 場景圖 v2 × 預測 v6a（SceneVerse 式方向）（2026-11-17）

- 建置：`logs/run_sg_v2_full.sh`；`llm_label_sg_gt_v2`、`llm_label_sg_pred_gnl390_v6a` 各 4898 場，全部 rc=0（`logs/sg_v2/master.log`）。
- 第一次評估 `eval_sg_pred.py --out v6a_sv_all` 在第 1383 場 nb6_scene0111 raise（objmap 物體名不在 GT 場景圖）：057_racquetball 物理模擬滾動 spawn x=0.6011 → 最終 x=0.7638，整顆在 hull 網格 x∈[0,0.70] 外，GT 實心 0 體素。全量逐場比對 GT v2 節點 vs gt_reproj 物體清單只有這 1 場不一致。
- 使用者決定（2026-11-17）：罕見情況只標註，不納入後續實驗 → `EXCLUDED_SCENES.json`（後續出題／篩題／規劃都讀它）。`v6a_sv_all.jsonl` 為中斷的部分輸出，不使用。
- 參考：全量 22576 個物體 xy 位移（spawn → 最終）>0.5 cm 56 個、>1 cm 38、>2 cm 25、>5 cm 15、>10 cm 3；最大者皆為球類／草莓。stkb 2562 對 on 的上方物體 xy 位移最大 0.0、|dz| 最大 0.1 mm → GT on＝放置紀錄仍成立。
- 正式評估：`eval_sg_pred_v2.py --out v6a_sv_all_r2 --all`（4897 場，排除 nb6_scene0111）→ `eval_sg_pred_runs/v6a_sv_all_r2{.jsonl,_summary.json}`。全體：
  on GT 2562／預測 3804／TP 2412／FP 代表群間 4／FP 涉及碎片 1388，recall 0.941、precision 0.634、recall｜兩端都找到 0.991；
  front GT 17304／預測 18839／TP 16725／FP 204／1910，recall 0.967、precision 0.888、recall｜兩端都找到 0.970；
  left GT 17253／預測 18470／TP 16623／FP 189／1658，recall 0.963、precision 0.900、recall｜兩端都找到 0.968。
  分 (子集, N) 完整表見 `_summary.json`。
- 補（2026-11-17）：全量 22576 物體網格模型逐一比對 hull 網格，超出 >2.5 mm 共 10 個；使用者確認排除條件＝超出 >1 體素（5 mm）→ 加排除 nb6_scene0056（055_baseball y 超出 24.9 mm）。其餘 8 個 ≤4.5 mm 不排除。
  **正式評估改為 `v6a_sv_all_r3`（4896 場）**；與 r2 相比只差 nb 6 物體組 1 場：front GT −5／TP −5、left GT −10／TP −10、on 不變，全體 recall／precision 到小數三位不變（left nb6 recall 0.964→0.963、precision 0.891→0.890）。r2 作廢。

#### 16.9.y 重新出題（GT 場景圖 v2 方向）步驟 1–3（2026-11-17，使用者確認規格）

- 新檔：`describe_v2.py`（抄 sp_tasks_p1.describe／resolve；方向讀 v2 矩陣；direction／conj／neg 要求 A 與錨點是桌面層）、
  `candidates_formal_v2.py`（抄 candidates_formal.py；輸出 `data/eval/llm_label_tasks_formal_cand_v2/candidates.json`）、
  `reuse_screen_v2.py`（輸出本目錄 `reuse_screen_v2.json`）。舊檔都不動。
- 一致性（全部通過）：2021 個候選場景 v2 vs 舊場景圖節點順序 0 場不同、on 0 場不同、質心最大差 0.6 mm；每格 pick_not_movable、b_name_dup 計數＝舊版；
  新舊都保留的 13136 個候選 name／support 適用性、條件、參考解相同；所有適用描述（不只抽到的）反解都恰好＝{A}。
- 候選：舊 13384 → 新 13313（共同 13136、只在舊 248、只在新 177；差異全來自 no_desc）。
- 沿用篩題：篩題只依 (scene, A, B)＋舊場景圖，不讀描述，故既有 screen_runs 結果依 key 沿用。
  不用新篩就確定的題 454／540；需新篩：已篩範圍內插入的新候選 14 題（必篩），另 7 格不足 20 題、以該格既有通過率估計往後約 21 題（估計值）。
  reuse_screen_v2.py 印的 need_max（合計 4100）是把既有範圍後所有候選都算進去的上限，不採用；正確數字見上（由 reuse_screen_v2.json＋screen_runs 推算）。
- 新 454 題型別：name 215、support 102、direction 108、conj 11、neg 18。
- 步驟 4（2026-11-17，使用者「好」）：`screen_formal_v2.py`（抄 screen_formal.py，判定流程一字不差；只篩沒篩過的 key，依新候選順序湊滿 20 即停）
  → `screen_runs_v2/`（v2run00_smoke 1 格 max 3、v2run01_* 9 格 max 60；move_group 同 official 參數、ROS_DOMAIN_ID=60）。新篩 27 題。
  `assemble_formal_v2.py` → **`data/eval/llm_label_tasks_formal_k20_v2/tasks.json`：540 題（27 格 × 20）**；各格走過 977 題候選，沿用 950、新篩 27，湊滿前無未篩空洞。
  與舊 540 題：同 (scene, A, B) 529 題（其中描述文字變了 277：抽到的類別變 255、類別同但錨點／關係變 22），換成新題 11 題。
  題型：name 259、support 111、direction 130、conj 20、neg 20（舊：273／77／65／34／91）。
  ⚠ 規劃 prompt 的場景圖文字（sp_names_formal.sg_text）仍是 3 cm 方向，G-G 規劃前須另開新檔改讀 v2 方向。
- 規劃 prompt 場景圖文字 v2（2026-11-17，使用者「可以」）：新檔 `sp_names_formal_v2.py`（sg_text_v2：格式同 sg_text，方向讀 v2 矩陣）、
  `plan_formal_gg_v2.py`（抄 plan_formal_gg.py；題目 k20_v2、題目與範例文字用 sg_text_v2、檢查器仍讀舊場景圖；加 --example-only）、
  `check_sg_text_v2.py`（→ `check_sg_text_v2.json`）。舊檔不動。
  檢查（全部通過）：① 540 題只讀文字反解描述皆恰好＝{A}（name 259、support 111、direction 130、conj 20、neg 20）；
  ② ontop_of／under 狀態與舊文字一字不差（540 題）；③ 方向狀態總數 4784＝v2 矩陣非 0 格數；
  ④ 範例 stkb3_scene0021：失敗計畫符號層被擋、正確計畫通過（move_group 同 official 參數，`logs/screen_v2/example_check_v2.log`）。
  對照：同 540 題若用舊 3 cm 文字，描述恰好指到 A 的只有 direction 24／130、conj 3／20、neg 5／20（name、support 不受影響）。
  尚未實際呼叫 LLM（遠端未連上）。
