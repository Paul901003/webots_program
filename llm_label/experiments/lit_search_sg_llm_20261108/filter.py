#!/usr/bin/env python3
"""filter.py — pool.json 標題＋摘要 regex 篩選（2026-11-08 規格，使用者確認）：
  SG  = scene graph(s)
  LLM = LLM / VLM / large language / vision-language / language model / GPT / foundation model
  PLAN= plan / planning / planner
  篩選條件 = SG ∧ LLM ∧ PLAN（拿掉第二輪的幾何/運動檢查條件）。
  另標 GEN（摘要提到 construct/build/generat/creat/perception/segment/reconstruct ＋ scene graph）＝可能自己生成場景圖，只供排序，不當條件。
  無摘要者只能看標題 → 另列 no_abstract_title_hits（標題含 SG 即列，供人工看）。
輸出 candidates.json、candidates.tsv。"""
import json, re
P = json.load(open("pool.json"))["pool"]
SG = re.compile(r"scene[- ]graphs?", re.I)
LLM = re.compile(r"\bLLMs?\b|\bVLMs?\b|large language|vision[- ]language|language models?|\bGPT|foundation models?", re.I)
PLAN = re.compile(r"\bplan(s|ning|ner|ners)?\b", re.I)
GEN = re.compile(r"(construct|build|generat|creat|reconstruct|segment|perception)\w*", re.I)
hit, noab = [], []
for p in P:
    t = (p["title"] or "") + " " + (p["abstract"] or "")
    if not p["abstract"]:
        if SG.search(p["title"] or ""): noab.append(p)
        continue
    if SG.search(t) and LLM.search(t) and PLAN.search(t):
        p["gen"] = bool(GEN.search(p["abstract"])); hit.append(p)
hit.sort(key=lambda p: (-p["gen"], -(p["cited"] or 0)))
json.dump(dict(rule=__doc__, n_pool=len(P), n_hit=len(hit), hits=hit, no_abstract_title_hits=noab), open("candidates.json", "w"), ensure_ascii=False, indent=1)
with open("candidates.tsv", "w") as f:
    for p in hit:
        f.write(f"{int(p['gen'])}\t{p['cited']}\t{p['year']}\t{p['venue']}\t{p['title']}\t{(p['ids'] or {}).get('doi')}\t{','.join(p['seeds'])}\n")
print("pool", len(P), "hits", len(hit), "gen", sum(p["gen"] for p in hit), "no_abstract_SG_title", len(noab))
