#!/usr/bin/env python3
"""fetch_openalex.py — 2026-11-08 補搜（使用者：重點是真的做語意場景圖＋LLM 規劃，最好連場景圖生成一起做）。
Semantic Scholar 連續 429（8 次重試皆失敗）→ 改 OpenAlex（filter=cites:W…，page 分頁；cursor 第 2 頁回 401）。抓引用種子的全部論文存 pool.json。
種子（OpenAlex 標題搜尋第一名；同一論文可能有多筆紀錄（arXiv/會議版），只取一筆＝可能漏抓引用另一筆的論文）：
  ConceptGraphs W4401414715（405）、SayPlan W4384268338（223）、VeriGraph W4404569814（13）、
  Hydra W4283332944（322）、3DSSG W3015373178（271）。括號＝OpenAlex cited_by_count（2026-11-08）。
"""
import json, time, urllib.request
SEEDS = {"ConceptGraphs": "W4401414715", "SayPlan": "W4384268338", "VeriGraph": "W4404569814",
         "Hydra": "W4283332944", "3DSSG": "W3015373178"}
SEL = "id,display_name,publication_year,cited_by_count,abstract_inverted_index,primary_location,ids"
def get(u):
    for k in range(6):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "lit-search"}), timeout=60).read())
        except Exception as e:
            err = e; time.sleep(3 * (k + 1))
    raise RuntimeError(f"{u}: {err}")
def abstract(inv):
    if not inv: return ""
    pos = sorted((i, w) for w, L in inv.items() for i in L)
    return " ".join(w for _, w in pos)
pool, meta = {}, {}
for name, wid in SEEDS.items():
    page, n = 1, 0
    while True:
        d = get(f"https://api.openalex.org/works?filter=cites:{wid}&select={SEL}&per_page=200&page={page}")
        if not d["results"]: break
        for w in d["results"]:
            src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
            p = pool.setdefault(w["id"], dict(id=w["id"], title=w["display_name"], year=w["publication_year"], cited=w["cited_by_count"],
                                              venue=src, ids=w.get("ids"), abstract=abstract(w.get("abstract_inverted_index")), seeds=[]))
            p["seeds"].append(name); n += 1
        page += 1; time.sleep(0.3)
    meta[name] = dict(id=wid, fetched=n, meta_count=d["meta"]["count"]); print(name, meta[name], flush=True)
json.dump(dict(meta=meta, fetched=time.strftime("%Y-%m-%d %H:%M"), pool=list(pool.values())), open("pool.json", "w"), ensure_ascii=False)
print("pool", len(pool), "no_abstract", sum(not p["abstract"] for p in pool.values()))
