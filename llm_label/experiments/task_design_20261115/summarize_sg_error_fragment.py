#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""summarize_sg_error_fragment.py — P-P 正式 244 題中「場景圖錯」61 題，依碎片節點是否參與拆分（使用者 2026-12-09「這個情況多嚴重」）。★ 新檔，只讀。
題目合併同 summarize_pp_final_maxw1285（238＋6）；三類取自其逐題表 RESULT_pp_final_maxw1285.md。
碎片＝預測場景圖 node_role＝frag（GT 網格多數決事後判定，LLM／檢查器看不到）。
「碎片相關」＝clip_items 中錯的名詞落在 frag 節點 ∨ goal_pred 含 frag 節點 ∨ 最後一輪計畫用到 frag 節點（＝上限，同題可能另有他錯）。
其餘：有名詞對到另一個 rep 物體 →「名詞對到別的物體」；否則「名詞對但描述找不到唯一節點」。另統計 244 題涵蓋場景的碎片節點數。
輸出 RESULT_sg_error_fragment.md（已存在 raise）。
"""
import collections, datetime, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import summarize_range0p2 as SR   # noqa: E402
import summarize_pp_final_maxw1285 as PF   # noqa: E402
OUT = HERE / "RESULT_sg_error_fragment.md"
if OUT.exists():
    raise FileExistsError(OUT)
S = set(SR.S4350.read_text().split()); K = {k for k, t in SR.load("llm_label_plan_formal_gg_v5b").items() if t["scene"] in S}
pn = SR.load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2"); pm = SR.load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2_maxw1285")
if len(K) != 244 or set(pn) != K or sorted(k[:10] for k in pm) != sorted(PF.NEW):
    raise RuntimeError("題目不符")
T = {k: (pm[k] if k in pm else pn[k]) for k in K}
cls = {}
for l in (HERE / "RESULT_pp_final_maxw1285.md").read_text().splitlines():
    m = re.match(r"\| (\S+) \| ([0-9a-f]{10}) \| \S+ \| [^|]+ \| (場景圖錯|LLM 規劃錯|執行失敗) \|", l)
    if m:
        cls[m.group(2)] = m.group(3)
if collections.Counter(cls.values()) != {"場景圖錯": 61, "LLM 規劃錯": 7, "執行失敗": 27}:
    raise RuntimeError(f"逐題表三類數不符：{collections.Counter(cls.values())}")
SG = SR.EV / "llm_label_pp_sg_bbox_occmalisBCEmpdp005p9_drop50"
role = {}
def roles(sc):
    if sc not in role:
        role[sc] = {int(a): b for a, b in json.loads((SG / sc / "scene_graph.json").read_text())["node_role"].items()}
    return role[sc]
C = collections.Counter(); rows = []
for k, t in sorted(T.items()):
    if cls.get(k[:10]) != "場景圖錯":
        continue
    r = roles(t["scene"])
    nf = any((not c["correct"]) and c.get("node_role") == "frag" for c in t["clip_items"])
    nw = any((not c["correct"]) and c.get("node_role") == "rep" for c in t["clip_items"])
    gf = any(g is not None and r.get(g) == "frag" for g in (t.get("goal_pred") or []))
    used = {t["ids"].index(s[f]) for s in (t["rounds"][-1].get("plan") or []) for f in ("target", "destination")
            if s.get(f) and s.get(f) != "table" and s.get(f) in t["ids"]}
    pf = any(r.get(i) == "frag" for i in used)
    lab = "碎片相關" if (nf or gf or pf) else ("名詞對到別的物體（無碎片）" if nw else "名詞對但描述找不到唯一節點（無碎片）")
    C[lab] += 1; rows.append((t["scene"], k[:10], lab, nf, gf, pf, nw, t["goal_status"]))
if sum(C.values()) != 61:
    raise RuntimeError("場景圖錯題數不是 61")
scs = sorted({t["scene"] for t in T.values()}); nfr = collections.Counter(); nodes = collections.Counter()
for sc in scs:
    r = roles(sc); nfr[sum(v == "frag" for v in r.values())] += 1; nodes.update(r.values())
tf = lambda b: "是" if b else "否"
L = ["# P-P 場景圖錯 61 題：碎片節點參與多少（2026-12-09）", "",
     f"- 產生：{Path(__file__).name}（{datetime.datetime.now().isoformat(timespec='seconds')}）；定義見程式 docstring。分母：244 題（三類取自 RESULT_pp_final_maxw1285.md）。",
     "- ⚠ 碎片相關＝上限：碎片出現在名詞／目標／計畫，不等於它是唯一失敗原因。", "",
     "| 類別 | 題數 | 佔場景圖錯 61 | 佔 244 |", "|---|---|---|---|"]
L += [f"| {k} | {v} | {v/61:.1%} | {v/244:.1%} |" for k, v in C.most_common()]
L += ["", f"244 題涵蓋 {len(scs)} 場；每場碎片節點數：" + "、".join(f"{n} 個 {c} 場" for n, c in sorted(nfr.items())) +
      f"；節點角色 {dict(nodes)}。", "", "## 逐題", "", "| 場 | key | 類別 | 名詞落在碎片 | 目標含碎片 | 計畫用碎片 | 名詞對到別的物體 | 目標判定 |", "|---|---|---|---|---|---|---|---|"]
L += [f"| {a} | {b} | {c} | {tf(d)} | {tf(e)} | {tf(f)} | {tf(g)} | {h} |" for a, b, c, d, e, f, g, h in rows]
OUT.write_text("\n".join(L) + "\n"); print("\n".join(L[:12]))
