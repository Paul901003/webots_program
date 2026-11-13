# 補搜：語意場景圖＋LLM 任務規劃（2026-11-08）
使用者：重點是真的在做語意場景圖用 LLM 規劃任務，最好連場景圖生成一起做。
- fetch_openalex.py → pool.json：OpenAlex 引用 ConceptGraphs/SayPlan/VeriGraph/Hydra/3DSSG 的論文，去重 988 篇（127 篇無摘要）。
  Semantic Scholar 連續 429 放棄；OpenAlex cursor 第 2 頁回 401 改 page 分頁。限制：每個種子只取 OpenAlex 一筆紀錄。
- filter.py → candidates.json/tsv：SG ∧ LLM ∧ PLAN（標題＋摘要）46 篇；無摘要且標題含 scene graph 39 篇另列。
- 人工依摘要分類（只讀摘要，未讀全文，不可當引用依據）：見對話回報；候選由使用者挑後再讀全文。
