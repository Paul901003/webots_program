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

---
# 第二輪：系統性搜尋（2026-11-03，使用者：「我叫你找相關論文」）
- 來源：Semantic Scholar citations API，抓引用 SayPlan(554)/LLM³(136)/VeriGraph(21)/Text2Motion(443)/ConceptGraphs(715) 的論文，去重 1,615 篇；S2 關鍵字搜尋 6 組×2 頁，10 次被 429 限流失敗、只進 16 篇；合計池 1,631 篇（165 篇無摘要，另以標題人工看過）。另加 2 次 WebSearch。
- 篩選規則（標題＋摘要 regex）：(桌面/操作/手臂/堆疊) ∧ scene graph ∧ (LLM/VLM) ∧ (motion plan/feasib/IK/collision/TAMP/verif/replan) → 11 篇；放寬成 graph/relation/predicate/symbolic → 再 9 篇。
- 依摘要初篩後讀全文（10 篇）：Prime the search（IJRR 2025, 2506.07062）、IVE（2505.07815）、Bridging Semantics and Kinematics（RO-MAN 2026, 2606.23157）、Lang2manip（2512.17062）、ConceptAgent（ICRA 2025, 2410.06108）、EPoG（ICRA 2026, 2602.04419）、VAP-TAMP（2604.26988）、LENS（2607.19633）、Onto-LLM-TAMP（2412.07493）、HALTER（2609.19413）。
- 依摘要排除（不讀全文；理由）：EmbodiedRAG（子圖檢索）、SG-CoT（歧義澄清）、GAVEL（BEHAVIOR-1K 符號層）、Context Matters（PDDL 目標放寬、非桌面）、Inter-LLM（大型家庭場景搬運）、BrainBody-LLM（無場景圖）、Meta-Optimization（軌跡最佳化程式搜尋）、ViLaIn-TAMP（雙臂、LLM→PDDL）、Cooking/FOON（食譜）、Lan-grasp（只做夾取部位）、Proactive Replanning 2508.11286（待確認場景）。

## STaLM / Prime the search（Lee, Joo, Lee, Kim, IJRR 2025, arXiv 2506.07062）— KAIST；引用 7（S2）
- 讀到：全文 16 頁（正文＋附錄 A–E；附錄 D/E 的 LLM 回應與 prompt 是圖，文字抽不出）。
- 任務：G-TAMP「在可移動障礙物中把物體搬到指定區域」（PyBullet，雙臂機器人只用右臂，廚房/大廳＋門；6 題 P1–P6，每題 50 次；物體 on/left/right/front/behind 目標）。
- 狀態給 LLM：**PDDL 式述詞**，含用運動規劃算出的幾何述詞 PICKOCCLUDEDBY / PLACEOCCLUDEDBY（先不考慮可移動物規劃路徑，再查掃掠體積與物體碰撞）。prompt：任務指示、domain 述詞與動作、物體、初始狀態、目標；並要求 LLM 先寫「possible challenges」（作者：不問這個，LLM 常違反前置條件，例：去拿被擋住的目標）。
- LLM 出 task plan（離散動作）→ Concretize：取樣連續參數（PRM 導航、夾爪姿態在預設 pitch/yaw 範圍內隨機取、IK、線性插值）→ 失敗就用已探索節點暖啟動 MCTS（hybrid action）。夾取位置為預先定義（作者假設 3）。
- 模型：gpt-4-turbo（溫度 1、一次 5 個計畫）；**也測 Llama3.1-8B-Instruct**（Table 3）：STaLM P1–P6 成功率 0.98/0.80/0.46/0.16/0.32/0.34，GPT-4 1.00/1.00/0.84/0.96/0.88/0.96；作者歸因：大模型較會逐步推理與遵循指示。
- 基線 **Iterative-Replanning（Reflexion 式：附前 2 次失敗計畫與哪步不可行的回饋，最多 5 次）**：P1–P6 0.00/0.08/0.12/0.00/0.36/0.00；作者：常把「連續參數沒取樣到」誤當成任務計畫錯。
- LLM 計畫失敗分析（Fig. 5）三類：**precondition violation（例：先拿被擋的物體）**、lack of 3D spatial understanding、partially achieved goals。
- 和我們：同＝桌面類搬運、LLM 讀關係述詞出動作序列、**幾何（運動規劃）檢查**、遮擋/壓住的前置條件、失敗類型「前置條件違反」、也試 8B 開源模型。異＝狀態是 PDDL 述詞非場景圖；LLM 只出離散計畫，可行性靠樹搜尋補，而非回饋重問。**最接近我們的 (a)(b)(c)(d)**。

## Bridging Semantics and Kinematics（Alabbas et al., RO-MAN 2026, arXiv 2606.23157）— Atlantic Technological University（愛爾蘭）；引用 0
- 讀到：全文 6 頁。
- 實機 UR5e＋Robotiq Hand-E＋手腕 D435；本地 RTX A4500。FastSAM＋Set-of-Mark 標號 → **Molmo2 8B（開源、本地）**依指令輸出 YAML 任務序列（pick-and-place 等原語、frame 名）→ **MoveIt Task Constructor** 產生無碰撞軌跡並執行。
- **無場景圖、無關係推理（只給標號影像）**；不可行序列「MTC 會規劃失敗」，但**沒有回饋重規劃**（作者列為未來工作）。
- 30＋30 次試驗；分 perception / translation / execution 三關：整體端到端 62%（37/60），execution 100%（37/37）。
- 和我們：同＝UR5e、MoveIt、開源 8B、本地。異＝無場景圖、無堆疊前置條件、無回饋迴路。參考價值：MoveIt 整合與「逐關卡成功率」報法。

## Lang2Manip（Din, Rosell, Akram, Hussain, ICARA 2025?, arXiv 2512.17062）— Khalifa University、UPC；引用 1
- 讀到：全文 7 頁。
- 工具論文：GPT-4 讀 Kautham 文字化的環境狀態（物體位姿、尺寸、空間關係），輸出 JSON 動作 pick/place/move/push（含夾取方向、放置位姿、指定 planner）；**輕量夾取規劃器依「上方/側面」方向加偏移量**；KDL IK；OMPL RRT 在 Kautham 規劃。IK 失敗「回報給符號層讓 LLM 重新考慮」（文字敘述，無實驗細節）。
- 實驗：模擬 Franka Panda 單一任務（筆與橡皮擦放入筆筒）20 次，成功 85%；motion planning 可行 92%；符號錯誤 10%。
- 和我們：同＝LLM 出 pick/place 序列、IK＋OMPL、IK 失敗回饋。異＝無場景圖、無堆疊、只有 1 個任務 20 次；評估薄弱。

## EPoG（Yang, Jiao et al., ICRA 2026, arXiv 2602.04419v2）— Beihang、BIGAI、UCLA、PKU；引用 5
- 讀到：全文 8 頁。
- 任務：家庭（ProcThor 46 場、5 個長時程搬運任務）＋實機行動機械手臂。場景圖為樹（House→Room→Receptacle→Object），邊＝on/contain，節點含幾何 primitive 與 bbox。
- **全域規劃不用 LLM**：目標圖與信念圖做 graph edit distance → pick/place/open/close 動作 → 拓撲排序＋A* 移動成本 DFS。LLM 只用於 (1) 推測未知物體位置、(2) **局部重規劃**：motion planner（VKC＋cuRobo）在執行前規劃，丟出四類例外 blocking / inaccessibility / collision / instability（例：拿杯子下面的書會不穩）→ LLM（CoT 範本）插入修正動作（暫放 parking area）。
- 數字（Table II）：純 LLM planner（最多重試 20 次）總成功 17.4%，Exploration+LLM 41.3%，Exploration+PoG（規則）100%，EPoG 91.3%（失敗＝複合例外時 LLM 局部規劃出錯）。模型未在文中寫明。
- 和我們：同＝場景圖 on 關係、motion planner 例外回饋給 LLM、「上面有東西／擋住」類例外。異＝主規劃是圖編輯＋搜尋，LLM 只負責修正；家庭行動機器人。
- 引到的 **GRID（Ni et al., IROS 2024）**、Jiao et al.「Sequential manipulation planning on scene graph」（IROS 2022，無 LLM）待查。

## ConceptAgent（Rivera, Byrd, Paul et al., ICRA 2025, arXiv 2410.06108）— JHU APL、JHU、MIT、DEVCOM ARL；引用 11
- 讀到：全文 15 頁（正文＋附錄 VII–XIII）。
- 任務：AI2-THOR 廚房物體重排（easy 30、moderate 20、hard 20）＋ Spot 實機 30 次。即時 3D 場景圖（ConceptGraphs 式，SAM＋CLIP）。
- LLM：ReAct 式工具呼叫；**Llama 3.1 8B 與 70B**（開源）；實機用 GPT-4。
- Precondition Grounding：LLM 先為每個工具產生 PDDL 前置條件（與人工 GT 比 37/38 正確、召回 88.1%），執行前形式驗證，不滿足 → 回報「哪些前置條件沒滿足」給 LLM。＋LLM-guided MCTS（LLM 展開、LLM 自評打分）。
- 數字：easy（Table II）ReAct-8B 10.26%、ToT-8B 8.11%、ConceptAgent-8B 13.89%（10 展開）/18.92%（20 展開）、ReAct-70B 22.5%。ablation（70B，moderate/hard）：Base 5%/5% → +PG 15%/10% → 全部 35%/15%。實機 20%（去雜亂後 40%）。
- 低階：Spot API 視覺伺服＋IK；**無 motion planner 可行性檢查進入規劃**；回饋是符號前置條件。
- 和我們：同＝場景圖、開源 8B、前置條件違反回饋（「告訴 LLM 哪條沒滿足」能幫助修正，PG 讓 70B 5%→15%）。異＝家庭行動操作、ReAct 逐步、無幾何檢查。

## VAP-TAMP（Oloo, Altaweel, …, Zhang, arXiv 2604.26988, 2026）— SUNY Binghamton、CMU、Ford、Agility；引用 3
- 讀到：全文 10 頁（含附錄 VLM prompt）。
- 任務：家庭行動操作（Segway＋UR5e＋2F-85；4 任務×25 次實機；OmniGibson 5 任務）。場景圖由 RGB-D 建圖＋實例分割＋**幾何規則**判 on/inside/near。
- **規劃由 PDDL planner 做（LLM/VLM 只解析目標、驗證述詞）**；MoveIt 做手臂規劃；執行前後用 VLM 逐條驗證前置條件/效果，不符 → 修正場景圖 → PDDL 重規劃。
- 數字：實機 VAP-TAMP 88%、OK-Robot 76%、COWP 69%；模擬「VLM-planner（LLM 直接出計畫）」很差。Gemini Vision。
- 和我們：同＝場景圖＋前置條件驗證＋MoveIt。異＝LLM 不規劃動作序列；行動操作。參考價值低（LLM 規劃 vs PDDL 的對照有用）。

## Onto-LLM-TAMP（Din, Rosell, …, Hussain, Robotics and Autonomous Systems 2026, arXiv 2412.07493v3）— Khalifa University、UPC、DLR；引用 2（S2 arXiv 版）
- 讀到：全文 14 頁（Table III 的 LLaMA/Cohere 細格文字抽取不完整）。
- **基底就是 LLM³**（論文明寫 "Building on the baseline LLM3 TAMP framework"）：PyBullet、桌面（UR 系列）、LLM 出 Pick/Place(x,y,z,θ) → RRTConnect；motion planner 失敗把原因回饋給 LLM 重算。
- 新增：廚房本體論（ontology）＋SPARQL 推出「先放餐具再放食物、大的先疊」等順序規則，寫進 prompt；YOLO（YCB 微調）＋FoundationPose 取位姿。
- 任務 10 個（含**疊盤子/杯子到 plate3**）；指標 TPSR（任務規劃成功）/ EXESR（執行成功）/ LLM 呼叫數。LLM³ 基線在物體順序改變時掉到 0–30%，Onto 版 ~98%。比較 GPT-4、Gemini、Cohere、LLaMA。
- 和我們：同＝桌面 YCB、LLM 出 pick/place、運動規劃失敗回饋、堆疊任務。異＝無場景圖（文字化位姿＋本體論規則）、依賴人工寫的領域規則、place 座標由 LLM 給（同 LLM³）。

## LENS（Liao, Holladay, Jayaraman, Posa, arXiv 2607.19633, 2026）— University of Pennsylvania；引用 0
- 讀到：正文 9 頁＋附錄 A（附錄 B–E 的 prompt/範例只略讀）。
- VLM（GPT-4o）只做「場景簡化」：剪掉無關物體、把堆疊等耦合物體合併成一個（以最底支撐物為 parent，合併後不可分開），再交給 **PDDLStream**（TAMP）／C3+ 接觸 MPC／π0.5 VLA。失敗（逾時 120 s、錯誤碼）就把上一次選擇與失敗訊息回饋給 VLM 重選。**LLM 不產生動作序列**。
- 場景表示（TAMP 版）：物體、位姿、質量、關係（stacked、on）、屬性（graspable）的 scene graph。
- 數字：TAMP 三環境 50 次（Heavy clutter、Clutter&Stack LENS 優於基線，數值在圖上）；C3+ 39/45 vs 17/30；VLA LIBERO 0.5→0.69。
- 和我們：同＝場景圖含 stacked/on、桌面、失敗回饋給 LLM。異＝LLM 角色是剪枝/合併，不是規劃。參考價值低。
- 引到待查：OWL-TAMP（arXiv 2411.08253）、VLM-TAMP（2410.02193）、2510.25548（VLM 推理約束 TAMP）。

## HALTER（Jiang, Yang, …, Lioutikov, arXiv 2609.19413, 2026）— KIT、UNC Chapel Hill；引用 0
- 讀到：正文 IV-C 為止＋Table I/II（IV-D/E 消融與結論略讀）。
- 用途：真機策略評估的「自動復原場景」。RGB-D 多視角＋GroundedSAM → 每物點雲 → **幾何規則判 on/in/under 的空間場景圖**（0.5 Hz 線上累積）→ LLM（**Qwen3.5-397B**）讀場景圖序列：評分完成度、**規劃復原動作序列（由學習的 X-VLA 技能執行）**、逐步驗證效果。few-shot 4 個範例。
- 對照「MP skills」：同樣的 LLM 規劃，但每步用 GraspNet 夾取姿態＋cuRobo 規劃 → Reset SR 65%（HALTER 76%、AutoEval 52%）；計畫有效率 84%。Franka＋2F-85，4 任務×25 次。
- 和我們：同＝幾何規則建的場景圖（on/in/under）→ LLM 出 pick/place 類動作序列、桌面。異＝執行用學習技能；用 397B 大模型；目的是復原而非任務規劃；無規劃階段的幾何可行性回饋。

## IVE（Lee, Ekpo, …, Shrivastava, Huang, CoRL 2025, arXiv 2505.07815v3）— University of Maryland、Capital One；引用 5
- 讀到：正文至 4.2（實驗 4.3 之後與附錄略讀）。和 VeriGraph 同團隊。
- 用途：**探索資料收集**（非任務規劃）。GPT-4o 把影像轉成場景圖（Stacked on、Near），Explorer 想像新場景圖＋技能序列，Verifier（VLM）依近期轉移判斷可行/穩定，不行就回饋重提；執行用 LangSAM＋AnyGrasp（偏好正上方夾取）、深度估放下高度。UR5e＋平行夾爪實機、VimaBench 模擬。
- 和我們：同＝場景圖 stacked on、動作序列＋可行性回饋、桌面。異＝目標是探索多樣性；可行性由 VLM 判斷（非 motion planner）；GPT-4o。參考價值低。

## 第二輪：由全文引用追到、依摘要排除（未讀全文）
- VLM-TAMP（arXiv 2410.02193）、OWL-TAMP（RA-L, arXiv 2411.08253）、VIZ-COAST（arXiv 2510.25548）：VLM 產生子目標或約束去引導傳統 TAMP 搜尋器，LLM 不直接出動作序列。
- GRID（IROS 2024, arXiv 2309.07726）：場景圖＋LLM 特徵＋**訓練的 Graph Attention Network** 預測子任務（非現成 LLM 直接規劃）。

---
# 第三輪補讀（2026-11-11）

## SayPlan（Rana et al., CoRL 2023, arXiv 2307.06135）— QUT、CSIRO、Adelaide；OpenAlex 引用 223（S2 554）
- 讀到：全文 50 頁（正文＋附錄 A–L）。附錄 F（逐條搜尋節點序列，Table 13–16）與 G Table 19（逐條計畫）的成功/失敗以顏色標示，pdftotext 抽不出顏色，逐條成敗只能從 Table 17/18（✓✗ 抽成 3/7）讀到。先前（2026-10-28）只讀正文＋部分附錄，RESULT 文獻表誤列「全文讀過」。
- 環境：Office（37 房、151 物件、真實辦公室）＋ Home（Stanford 3DSG Klickitat，3 層 28 房 112 物件）；場景圖預先建好、JSON，節點含 type/location/affordances/state/attributes/position，關係 ontop_of / inside_of / inside_hand 及開關狀態。
- LLM：GPT-4（語意搜尋另比 GPT-3.5）；固定 prompt ≈3900 token；重新規劃最多 5 次。
- 任務（附錄 C，90 條，每條 1 次）：
  - Simple Search 30：每條註明測哪種圖推理——無語意線索、依節點名、依屬性、依父節點、依子節點、依兄弟節點、否定、合取、合取＋否定、多個答案。
  - Complex Search 30：圖上沒有直接寫的資訊（世界知識推斷、子節點數量、節點距離、數字性質、使用者提示、無解、限定範圍搜尋）。
  - Simple Planning 15、Long-Horizon Planning 15：自然語言指令，需搜尋＋因果推理＋操作（開冰箱才能拿）。
- 評估：搜尋＝是否找到正確子圖（對照人類＋GPT-3.5）；規劃＝Correctness（目標對、合乎人會怎麼做）＋Executability（圖模擬器上可執行），對照 LLM-As-Planner（開迴路）、LLM+P（只加路徑規劃、無重規劃）。
- 數字：搜尋 Simple 86.7%（兩環境）、Complex 73.3%；GPT-3.5 0–6.6%。規劃（Table 3）SayPlan Simple Corr 93.3/Exec 100、Long Corr 73.3/Exec 86.6；Table 17/18 逐條：Simple 正確 14/15、可執行 15/15；Long 正確 11/15、可執行 13/15，與 Table 3 一致。
- 失敗型態（§5.1、§6）：否定（「沒有 X 的房間」）、距離推理、數量推理。附錄 H：房間節點 30→300，失敗全來自超過 8192 token 上限。
- 和我們：同＝場景圖 JSON 給 LLM、圖模擬器前置條件回饋、重規劃；prompt 結構我們沿用。異＝行動機器人多房間、場景圖階層＋屬性、指令不給 ID（要先在圖上找到目標）、GPT-4、每條只跑 1 次、Correctness 為人工判定。

# 第四輪：VLA 端到端對照候選（2026-12-09，使用者：要能直接跑、不微調、自然語言控制手臂）
⚠ 以下由 web-fetch 讀 HTML 版；附錄多半只有模型摘要（標「摘要」者未逐字核對）。

## π0（arXiv 2410.24164v3）
- 讀到：正文 I–VII 逐字；附錄只摘要。
- UR5e：「a wrist-mounted and over-the-shoulder camera, for a total of two camera images」、7 維狀態/動作；雙臂 UR5e 3 張影像。輸入＝多張 RGB＋語言＋本體狀態；不足 3 張的影像槽遮掉。action chunk H=50；UR5e 20 Hz 每 16 步重推論（摘要）。
## openpi README（github Physical-Intelligence/openpi）
- 官方唯一標 0-shot 的：pi0-FAST-DROID（「table-top manipulation tasks 0-shot in new scenes on the DROID robot platform」）、pi0.5-DROID（Inference）、ALOHA 固定任務。base 權重只標 Fine-Tuning。**無 UR5/UR5e 權重**，examples/ur5 只是微調範本。推論 >8 GB、LoRA >22.5 GB、全量 >70 GB。
## OpenVLA on UR5e（arXiv 2606.30456v1，Luqia，預印本）
- 讀到：摘要–5.5 前段；6–8 節未讀。UR5e＋Robotiq 2F-140＋D435 第三人稱＋手腕 webcam。零樣本：「stable but largely invariant motion」；微調（415 段示範、4×A100 約 72 h）後對影像內容不敏感；全篇無成功率數字。
## DROID（arXiv 2403.12945v2）
- 讀到：正文 I–VI 逐字；附錄 B/E/F 只摘要。Franka Panda＋**Robotiq 2F-85**；兩台外部 ZED 2（三腳架、可移動，1417 個視角）＋手腕 ZED Mini；15 Hz（摘要）；政策輸入 128×128。成功率只在圖上（相對：贏次佳 22%/17% 絕對值）。
## π0.5（arXiv 2504.16054v1）
- 讀到：正文 I–VI 逐字；附錄只摘要。評估全在真實行動雙臂機器人（家庭），正文無 DROID/Franka、無模擬、數字只在圖上。約 2B PaliGemma＋300M 動作專家（摘要）。
## sim-evals（github arhanjain/sim-evals）
- Isaac Sim 的 DROID 環境，「tuned to work zero-shot with DROID policies trained on the real-world DROID dataset」；範例跑 pi0-FAST-DROID、pi05_droid_jointpos；建議 joint position 動作空間。**無公開成功率**；相機配置 README 未寫。

## LLM³（Wang et al., IROS 2024, arXiv 2403.11552v3）— 補讀全文（2026-12-09，使用者問「一般論文是不是先移除會碰撞的物體、路徑越直接越好」）
- 讀到：arXiv HTML v3 全文（I–V、Alg. 1、Fig. 3 prompt 文字、Table I/II、參考文獻）；HTML 無附錄；圖 2/4/5/6 只讀到圖說；PDF 與 GitHub 程式碼（AssassinWS/LLM-TAMP）這次未讀（我們的檢查器句型先前是照該程式碼 pb_env.py 寫的）。
- 運動失敗回饋（III-C）：分「碰撞」與「不可達」兩類，三個樣板：「The goal configuration is in collision with object.」「The goal configuration has no feasible IK solution.」「The goal configuration is collision-free and reachable.」（最後一個是可行）。
  default planner 只回二值訊號，作者另加 IK solver＋碰撞檢查器產生這些回饋。Alg. 1：每個動作附 (action, mp_feedback)，第一個沒有軌跡的動作就停；計畫可行但目標未達時另給 task_feedback（文字未給）。
- 有沒有點名擋路物體：**論文正文沒有說**（樣板寫 "in collision with object."，沒有填好的例子，看不出 object 是字面還是佔位符）。我們的「in collision with object O_a, O_b」點名做法依據是程式碼，不是論文正文。
- LLM 怎麼用回饋（III-B、Fig. 3）：問 LLM 失敗原因、能否改該動作參數、要不要撤回之前成功的動作；backtrack／scratch 兩版。IV-B：backtrack 時 LLM 常只調直接失敗那個動作的參數、不回頭改前面的動作。**正文沒有描述「先把擋路物體移走」的例子**（Fig. 2(a) 圖說提到例子，圖未讀）。
- 運動規劃（III-C、IV-A）：BiRRT（PyBullet），輸入末端目標位姿；**沒提直線接近／退開段、路徑簡化或平滑**。LLM＝GPT-4 Turbo。
- 消融（Table I，box packing，每設定 10 次）：有回饋 vs 無回饋，%SR 例：Backtrack Hard 60 vs 40、Setting 2 Small 80 vs 30（抽取的 Hard 與 Small 欄每列相同，可能是抽字錯誤，待對 PDF）；作者結論：回饋使 #LM、#MP 下降、%SR 上升；backtrack 與 scratch 無明顯優劣。**沒有「有無點名物體」的消融**。
