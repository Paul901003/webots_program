# 文獻筆記：LLM 規劃、場景圖給 LLM 的方式（2026-10-21）

閱讀方式：arXiv / ACL PDF → `pdftotext` 純文字，**正文逐行通讀**（附錄除特別註明外未讀，參考文獻未讀）。
引文為原文逐字；頁碼以章節標示。檔案：scratchpad `papers/full/{llmp,modulo,sayplan,tsgbench,talkgraph}.txt`（未進 repo）。

---

## 1. LLM+P（Liu et al., arXiv 2304.11477v3）— 正文全讀

- **分工**（§I、§III-C、Fig.1）：LLM「outputs a problem description suitable as input to a general-purpose planner」→「solves the problem using the general-purpose planner」→「converts the output of the planner back to natural language」。
  LLM 只寫 **problem PDDL**（初始狀態、目標）；**domain PDDL（動作前置/效果）由人類專家提供**（§III-C「a human expert can provide a domain description (i.e. action preconditions and effects)」）。
- **沒有驗證回饋循環**：流程單向；失敗分析「Most failed cases are due to mis-specified problem files」，未描述修正機制（§V-C Findings LLM+P 1）。
- **context（一組範例 problem↔PDDL）是關鍵**：「Without the context … LLMs fail to produce correct problem PDDL files」（§V-C Findings LLM+P 2）；表 I 無 context 的 LLM+P⁻ 全 0%。
- 模型：GPT-4（temperature 0）；規劃器 Fast Downward（§V-B）。
- **LLM 當規劃器（LLM-AS-P）的失敗原因**（§V-C）：「lacks the ability to reason about preconditions」；BLOCKSWORLD「cannot keep track of properties like ON and CLEAR」；「The hardest domains are the ones with complex spatial relationship」。
- 表 I（成功率 %）BLOCKSWORLD：LLM-AS-P 無 context 20、有 context 15（30 含非最佳）、ToT 0（5）、LLM+P 90。
- 註：**SayPlan 論文裡的「LLM+P」不是本篇方法**，而是 SayPlan 自己的消融基線（只加路徑規劃器、無 replanning）（SayPlan §4）。

## 2. LLM-Modulo（Kambhampati et al., ICML 2024, arXiv 2402.01817v3）— 正文全讀

- **主張**（摘要）：「auto-regressive LLMs cannot, by themselves, do planning or self-verification」；LLM 應作為「universal approximate knowledge sources」，並反對只把 LLM 當翻譯器（點名 Liu et al. 2023 = LLM+P：「using LLMs only as glorified translators」，§1）。
- **架構**（§3）：「a Generate-Test-Critique loop, with the LLM generating candidate plans and a bank of critics critiquing the candidate」；critic 回饋由 Meta (Backprompt) Controller 彙整「passes a processed version of them to the LLM as the next iterative prompt」（§3.2）。
  正確性保證來自外部 critic：「the soundness of the LLM-modulo framework is inherited from the soundness of the correctness (hard) critics」。
- **LLM 在架構中的多重角色**（§3.4）：猜候選計畫、把計畫轉成 critic 用的格式、幫使用者補完不完整的需求、幫專家取得領域模型。
- **數據**：
  - 表 1（PlanBench, Blocksworld, 自主模式）：GPT-4o one-shot 28.33%、Claude-3-Opus 48.17%、LLaMA-3 70B 12.6%、GPT-4 34.3%；混淆名稱的 Mystery BW 全部 ≤ 4.3%。§2.1：「only about 12% of the plans that the best LLM (GPT-4) generates are actually executable」。
  - §4：以 VAL 當外部驗證器回饋，Blocks World「improves to 82% within 15 back prompting rounds」，Logistics 70%，Mystery BW 約 10%。
  - §2.2：LLM 自我批判（self-critique）不會改善，甚至更差。
- **§3.5 自承**：「when the underlying problem is actually solvable by such combinatorial solvers, it can be orders of magnitue more resource efficient to use them」（若傳統求解器可解，直接用求解器效率高得多；LLM-Modulo 的價值在問題超出 PDDL 表達力時）。

## 3. SayPlan（Rana et al., CoRL 2023, arXiv 2307.06135v2）— 正文全讀 + 附錄 A/B/H/J/K/L

- **流程**（Alg.1）：Stage 1 語意搜尋（LLM 對收合的 3DSG 下 expand/contract）→ Stage 2 因果規劃（LLM 產生高階計畫 → 路徑規劃器 Dijkstra 補導航 → scene graph simulator `verify_plan` 前向模擬 → 文字回饋 → replan，**上限 5 次**，§5.2）。= LLM-Modulo 式（LLM 產生、驗證器檢查、回饋循環）。
- **場景圖給 LLM 的內容**（§3.2）：JSON；節點例 `{name, type, location, affordances, state, attributes, position}`；邊只有階層/拓撲連接（`kitchen↔coffee machine`）；**沒有左右/前後等方向關係**，有 3D `position`。object 的 `state` 如 `inside_of(wardrobe1)`（附錄 L）。
- **token 管理**：靜態 prompt ≈3900 tokens（附錄 A）；收合後全圖 token 減少 82.1%（office）/60.4%（home）（§5.1）；附錄 H：所有失敗皆因超過 GPT-4 8192 token 上限。
- **模型能力**：表 1 語意搜尋 GPT-3.5 簡單/複雜 6.6%/0.0%（office）、0.0%/0.0%（home）；GPT-4 86.7%/73.3%。「SayPlan (GPT-3.5) consistently failed to reason over the input graph representation, hallucinating nodes」。
- **LLM 在圖上的弱點**（§5.1、§6 Limitations）：「fails at simple distance-based reasoning, node count-based reasoning and node negation」。
- **iterative replanning 是可執行率關鍵**（表 3）：long-horizon 可執行率 LLM-As-Planner 0.0%、LLM+P(消融) 13.3%、SayPlan 86.6%。
- 實機：夾取等技能由 RGB-D 夾取偵測模組 + 行為樹完成（附錄 B.1），LLM 不決定夾取姿態。

## 4. TSG Bench（Yang et al., ACL 2025）— 正文全讀

- **任務**：場景圖理解（SGDS 五選一描述、SGQA 跨多個三元組推理的問答）與生成；場景圖為**三元組**（source, edge, target），內容為以人手動作為中心的日常場景（非桌面空間關係）。**未比較不同的場景圖格式**。
- **表 2（零樣本）**：Qwen-2.5-7B SGDS 93.60 / SGQA EM 73.40；Mistral-7B 90.14 / 58.20；Claude-3.5-Sonnet 98.40 / 90.60；GPT-4o 96.40 / 84.80。生成任務 7B F1 < 15。
- **提示技巧**（表 4）：10-shot 大幅改善 7B 的生成（Qwen-2.5-7B SA-SGG 9.39→39.96）；CoT 對 Mistral-7B 的 QA 有幫助（58.20→68.00），對 Qwen-2.5-7B 幾乎沒有（73.40→72.00），作者推測「longer prompts introducing confusion」（§5.3）。
- **錯誤修正**（§5.4、表 5）：告知錯誤類型時修正效果顯著提升（GPT-4o overall 40.04→64.80）。
- **幻覺**（表 6）：小模型幻覺較多（Mistral-7B 616 vs Claude-3.5-Sonnet 17，1,188 筆）。

## 5. Talk like a Graph（Fatemi et al., arXiv 2310.04560v1 / ICLR 2024）— 正文全讀

- **研究**：同一張抽象圖用不同文字編碼給 LLM（PaLM 62B；容量比較用 PaLM 2 XXS–L），任務為邊存在、度數、節點數、邊數、相連節點、環檢查（非規劃、非場景圖）。
- **R2 編碼影響大**（§3.1）：相連節點任務 adjacency 19.8% vs incident 53.8%；「the incident encoder encodes the graph structure in a way that makes the relevant information more accessible, i.e., in close proximity, to the LLM」。incident = 每個節點列出自己的鄰居。
- **問題用應用情境措辭較好**（§3.2）：PaLM 2-XXS 零樣本邊存在 42.8%→60.8%。
- **多種關係詞不會傷害、甚至有幫助**（§3.3）。
- **R3 模型越大越好**（§3.4），但邊存在受容量影響小。
- **缺乏全域圖模型**（§3.5）：「disconnected nodes」近 0%——LLM 處理「沒有連線」的資訊很差，因為編碼只明列存在的邊。
- **干擾敘述有害**（§4.2）：「Distractive statements in the graph encoding function disrupt the performance」；邊少、編碼短的圖表現較好。few-shot 範例即使與題目分布不同也有幫助（主要作用是說明任務）。
- **簡單任務用簡單提示**（§3.1）：零樣本 CoT 在基本圖任務上比零樣本差。

---

## 對本專案的對照（事實與推論分開）

**事實（我們的數據）**：同 60 題 GT 關係，BFS 60/60 得最短可行計畫；LLaVA-NeXT 8B 最佳版第一輪 37/60、6 輪內 56/60，且照抄範例結構/視角（`experiments/plan_stkb3_sayplan_*`）。

**文獻支持的觀察**：
1. 我們的架構（LLaVA 產生計畫 → 符號檢查器 → 回饋）＝ LLM-Modulo / SayPlan 式；plan/ Stage 6 core 同此設計。
2. LLM+P 與 LLM-Modulo §3.5 皆指出：問題可被傳統求解器解時，求解器更可靠/更有效率（我們的 BFS 結果與此一致）。
3. 給 LLM 的場景圖：SayPlan 不放方向關係（放 position）；Talk like a Graph 指出「相關資訊放在一起（incident）」「減少干擾敘述」有幫助；LLM 對「沒有關係」的推理很差。
4. 小模型：TSG Bench 7B 做單純比對尚可、跨多關係推理明顯落後；SayPlan GPT-3.5 在圖上推理幾乎失敗。

**【待驗證假設】**（尚未實驗）：對 8B，在場景圖文字中直接寫出每個節點的衍生狀態（例：「上面壓著 O1；可直接 pick：否」），並移除與任務無關的每視角左右/前後，會提高第一輪可行率。
