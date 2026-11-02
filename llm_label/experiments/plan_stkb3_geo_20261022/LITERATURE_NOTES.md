# 相關論文全文筆記（2026-11-02 起，使用者要求「讀完才知道」）

每篇記：讀到的範圍、任務/場景、場景圖、LLM 角色與模型、檢查/驗證、低階動作（夾取/路徑）、執行、指標與數字、和我們的異同。
期刊/引用數：Semantic Scholar 2026-11-02（OpenAlex 另註）。

## VeriGraph（Ekpo et al., ICRA 2026, arXiv 2411.10446v3）— University of Maryland, College Park；引用 21
- 讀到：全文 8 頁＋參考文獻。
- 任務：桌面；四組（blocks、kitchen、tangram、tableware），3–7 物體；任務群：tangram、rearrange（參考影像）、language instruction、stacking（所有積木疊成一疊，需拆其他疊）。
- 場景圖：由單張影像用 VLM（GPT-4V）產生；節點＝物體，邊關係集 R＝{in, on}；全域物體名詞典 D 放進 prompt。GT 場景圖由 GPT-4V 產生後人工修正。
  場景圖生成評估（Table I，F1 節點/邊、Exact Graph Accuracy）：Blocks GPT-4V 1.00/1.00/1.00、LLaVA 0.30/0.07/0.00；Kitchen GPT-4V 0.98/0.87/0.65；Tableware GPT-4V 0.99/0.95/0.89。
- LLM：GPT-4 當 task planner；輸入初始場景圖＋目標場景圖＋約束 C＋動作集 A；動作例 move(物, 從, 到)。
- 驗證（III-B）：純圖層級的前置/後置條件。例：move 前檢查該物體上面沒有東西（沒有指向它的 on 邊）；執行＝刪舊支撐邊、加新支撐邊；最後與目標場景圖比對。
- 迭代（Alg. 1）：每輪 LLM 最多提 k 個動作（選 3）＋end token；執行到違規為止，已驗證的動作保留、圖更新為目前狀態，回饋＋目前圖給 LLM；錯誤計數 τ，連續違規達門檻 t（選 5）停止；成功一輪則 τ 歸零。
- 低階/執行（IV-F）：只有實機示範；LangSAM 取遮罩→投影 3D→AnyGrasp 預測夾取姿態→由目的物點雲估放下高度；開迴路執行；**規劃階段不做任何幾何/運動規劃檢查**；只給定性結果。
- 指標：計畫在初始場景圖上執行後的圖是否等於目標圖（Table II）。Stacking：SayCan 0.07、VILA 0.62、Ours(Direct) 0.35、Ours 0.65。
- 觀察：「給 GT 場景圖時，iterative planner 幾乎全部成功」；失敗多來自場景圖生成錯誤；建議高能力 VLM 產場景圖＋本地 LLM 規劃。
- 和我們：同＝場景圖（on 關係）→LLM→圖層級前置條件檢查（上面有東西不能拿）→回饋重規劃；也把 GT 場景圖當上限測。異＝無幾何/運動規劃檢查（我們有 MoveIt 夾取檢查）、用 GPT-4、動作 move 一步完成（我們 pick/place 分開）、每輪部分執行並保留已驗證動作（我們整份重來）。

## Dinesh & Park 2025（arXiv 2510.27558v1，未發表預印本）— KAUST；引用 0
- 讀到：全文 13 頁（正文＋附錄＋補充材料 prompt 與場景圖範例）。
- 硬體：實機 UR10e＋OnRobot RG6＋Zivid 2 手腕 3D 相機；無模擬。
- 場景圖：NetworkX、階層 JSON，「設計取自 SayPlan」；節點含 affordance、座標、things_to_know；邊＝containment（contains）。初始圖由 LLM 產生（I-A、I-B、II-A）或人工建（其他）；執行中由 LLM 用工具 add/edit 更新。
- LLM：Gemini 2.5 Pro（推理模型）產完整計畫；GPT-4.1 依計畫逐步 function calling 執行；Qwen2.5-VL 32B/72B 做感知（bbox、指點）。全部現成、不微調。
- 低階：cuRobo 路徑規劃；**夾取固定在物體質心**（作者假設）；motion planner 只考慮自碰撞與靜態障礙（桌），**不考慮可操作物體間的碰撞**（作者假設，且承認造成失敗）。放置點由 VLM 指點。
- 驗證/回饋：無獨立符號檢查器；每次工具呼叫回傳 success/failure（含原因），GPT 失敗時告知使用者、重規劃、重試。
- 實驗：少量試次（I-A 10、III-B 20、其餘各 5），自訂三指標 PF/TCR/SGH（作者自承無既定 benchmark）；含積木疊高（II-A）、河內塔（II-B，AprilTag 取代感知）。數字：II-A PF/TCR/SGH 100/100/100；III-C 80/60/100；I-B1 TCR 20。
- 和我們：同＝現成模型、不微調；場景圖 JSON（SayPlan 式）；桌面 pick/place；接路徑規劃。異＝真機開迴路執行、無符號前置條件檢查器、夾取取質心、物體間碰撞不建模、用 GPT-4.1/Gemini（閉源大模型）、評估試次少且指標自訂。

## DELTA（Liu et al., ICRA 2025, arXiv 2404.03275v3）— Robert Bosch GmbH、University of Stuttgart；引用 73
- 讀到：全文 7 頁。
- 任務：家庭場景行動機器人長時程任務（PC 組裝、餐桌布置、打掃、居家辦公；Laundry 當 one-shot 範例）；3D Scene Graph dataset（Armeni）4 個場景、7–12 房間、16–42 物品；每次只能搬一件。**非桌面夾取，無手臂/運動規劃**。
- 場景圖：預先建好、完全可觀測；Python 巢狀 dict；房間鄰接、物品屬性（accessibility、狀態、可做動作）。
- LLM 角色：產生 PDDL domain 檔（one-shot）→ 修剪場景圖（只留相關物品）→ 產生 PDDL problem 檔 → 把目標拆成子目標；**真正規劃由 Fast Downward（seq-opt-lmcut，逾時 60 s）做**。驗證用 VAL；PDDLGym 取世界狀態。
- 模型：GPT-4o、GPT-4-turbo、Llama-3.1-70B（4-bit）；基線全用 GPT-4o。每實驗 50 次、共 600 次。
- 數字（Table II 成功率 %，GPT-4o）：DELTA PC 98、Dining 100、Cleaning 80、Office 74.67；SayPlan（作者自行實作，重規劃上限 4）68.67/70.67/54/40；LLM-As-Planner 70/38.67/0/0。DELTA 用 Llama-3.1-70B：34.67/23.33/0/0.67（作者推測參數量造成）。
- 失敗分析（Fig. 4）：600 次中 planner 逾時 21、predicate 錯 37、缺屬性 25、缺前置條件 19…（都是 LLM 產生 PDDL 時的錯）。
- 和我們：同＝場景圖給 LLM、現成模型、報告失敗類別。異＝LLM 不直接出動作序列（轉 PDDL 給傳統規劃器）、導航/搬運任務、無幾何檢查、無手臂。可參考的是「失敗類別統計」寫法與「開源模型明顯比 GPT-4o 差」這個對照。

## LLM-GROP（Ding et al., IROS 2023, arXiv 2303.06247v4）— SUNY Binghamton、Meta AI；引用 266
- 讀到：全文 7 頁。
- 任務：行動機械手臂擺餐桌（餐具 3–5 件，8 個任務），Gazebo 模擬每任務 20 次；實機 Segway＋UR5e 示範。
- LLM 角色：GPT-3（text-davinci-003, temp 0.1）只提供「常識擺法」：先產生符號空間關係（左/右/上），用 ASP 規則檢查邏輯矛盾、矛盾就重問；再問幾公分→算出座標，加 2D 高斯取樣＋拒絕規則（不重疊、不超出桌面）。
- 規劃：任務與運動規劃由 GROP（他們先前的方法）計算導航站位的效用；**LLM 不產生動作序列**。**夾取在實機為 hard-coded 程序**。**無場景圖**。
- 指標：5 位研究生依 1–5 分規則評照片（3200 張評分）＋執行時間。
- 和我們：同＝LLM＋TAMP、桌面擺放。異＝LLM 只給擺放常識、不規劃動作；無場景圖；評估是人評分。參考價值低（只限「LLM 給放置位置」這點）。

## Text2Motion（Lin, Agia et al., Autonomous Robots 2023, arXiv 2303.12153v5）— Stanford；引用 443
- 讀到：全文 30 頁（正文＋附錄 A–D）。
- 任務：桌面 TableEnv（模擬，Franka Panda）：箱子、hook、rack；6 任務（長時程、lifted goal、partial affordance perception），每任務 10 個隨機幾何種子；實機示範。
- 場景描述：**物體清單＋關係述詞列表**，述詞 on(a,b)、**under(a,b)**、inhand(a)，由手寫幾何規則（AABB 位置/相交）判定（附錄 B.1）。不是 3D 場景圖，但等同符號關係圖。
- LLM：text-davinci-003（shooting 出整段計畫）、code-davinci-002（打分、產生候選），溫度 0，不微調，few-shot（附錄 B.2 共 11 個範例）。先由 LLM 預測目標述詞集合，再判斷計畫是否到達。
- 幾何可行性：**學習的技能庫**（Pick/Place/Pull/Push 各一個 policy＋Q 函數 ensemble＋動力學模型，1M 樣本/技能訓練）；用 STAP（CEM 最佳化參數）估整串技能成功率＝Q 值乘積；Pick 的參數＝夾取姿態（由 policy 輸出、CEM 最佳化）；碰到非目標物體＝失敗。OOD 偵測（Q 值變異）擋下符號錯誤技能（例：手上沒有卻 Place）。
- 規劃：shooting（LLM 出 K=5 整串→幾何評分）＋greedy-search（每步 LLM 出 K=5 候選×幾何分數）的混合；**全部在執行前完成**；執行閉迴路但不做任務層重規劃。
- 數字：Text2Motion 整體 82%（摘要），先前語言規劃方法 13%；myopic 的 SayCan/Inner Monologue 成功率 < 20%（但子目標完成 50–80%）；goal prediction 比 stop scoring 高 10%。
- 失敗分類：planning failure vs execution failure（Fig. 6）。
- 和我們：同＝桌面、LLM 出技能序列、on/under 述詞（**under 有前例**）、執行前做幾何可行性檢查、分規劃失敗/執行失敗。異＝幾何檢查用學習的 Q 函數（需訓練）而非 MoveIt；狀態是述詞清單非場景圖；GPT-3 系列。

## ConceptGraphs（Gu et al., ICRA 2024, arXiv 2309.16650v1）— U Toronto、U Montréal、MIT、DEVCOM ARL、JHU APL、JHU、UMass；引用 290（OpenAlex）
- 讀到：正文＋附錄 A1–A6（參考文獻未逐條讀）。
- 建圖：posed RGB-D 序列 → SAM 類別無關遮罩 → CLIP（或 DINO）特徵 → 投影 3D、DBSCAN 去噪 → 跨視角關聯（幾何相似＝最近鄰比例、語意相似＝CLIP cosine，相加，閾值 1.1，貪婪指派）→ 融合（特徵平均、點雲聯集）。節點文字：LLaVA-7B 對最佳 10 視角描述→GPT-4 摘要成 tag。邊：3D bbox IoU → 最小生成樹 → GPT-4 判斷「a on b / b in a」。
- 評估：Replica 由 AMT 人評：節點標籤正確 ~0.71、邊正確 ~0.88；開放詞彙語意分割 mAcc 40.63。
- 規劃：每個物體轉成 JSON（id、bbox、tag、caption）給 GPT-4，**只回答「哪個物體最相關」**，再交給下游（抓取、導航）；作者明說「不專注於 LLM 規劃」，指向 SayPlan。Spot 抓取示範為定性。
- 和我們：同＝**語意圖前端幾乎同構**（SAM＋CLIP、多視角關聯、物體級節點、on 關係、轉 JSON 給 LLM）。異＝需要深度（RGB-D）；關係由 LLM 依 bbox 猜（我們是幾何/GT）；規劃只做物體檢索，沒有動作序列與可行性檢查。

## RoboEXP（Jiang et al., CoRL 2024, arXiv 2402.15487v2）— Columbia、UIUC、Amazon、PKU、NUS；引用 90
- 讀到：全文 26 頁（正文＋附錄 A–D；參考文獻未逐條讀）。
- 任務：**互動式探索**——實機桌面（xArm 7＋軟夾爪＋手腕 RealSense D455），打開抽屜/門、拿起上面物體，找出藏起來的物體並建「動作條件場景圖」（ACSG：物體節點＋動作節點；邊含 物→物 on/inside/belong、物→動作、動作→物、動作→動作前置條件）。5 類任務 × 10 設定。
- 感知：GroundingDINO＋SAM-HQ（預定義標籤）、per-instance CLIP；多視角 2D→3D 合併（3D IoU＋特徵＋標籤相似＋信心），體素表示；深度測試判斷記憶過期。
- 決策：GPT-4V 當 proposer（選技能：開門抽屜／拿起上面物體／不動作）與 verifier（判斷是否有物體擋住動作→加前置條件邊）；換 LLaVA-v1.6-34b 成功率 25% vs GPT-4V 95%（Table 4）。
- 低階：7 個手寫動作原語；**拿取只考慮正上方**，取點雲最高點平均當夾取點；門/抽屜用把手 PCA 與法向量；**沒有用 motion planner 做可行性檢查**。
- 指標：Success＝輸出圖與 GT 完全一致；Object Recovery、State Recovery、Unexplored Space、Graph Edit Distance。錯誤分 perception / decision / action。
- 和我們：同＝桌面、多視角＋SAM＋CLIP 建物體級圖、on 關係、「先移走上面/擋住的物體」前置條件。異＝目標是探索建圖而非任務規劃；需深度；動作原語手寫；決策用 GPT-4V。
