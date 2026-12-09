#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""stats_blocker_feedback_b1.py — SPEC_blocker_feedback_stats.md §2-B 的只讀部分（使用者 2026-12-09「都跑」）。★ 新檔，只讀。
244 題（合併同 stats_blocker_feedback.py）。對每筆不可夾 grasp 紀錄、每筆失敗 place 紀錄，逐候選讀原紀錄已存欄位判定「誰擋住」：
  grasp 候選（grasp_closedform_approach／grasp_lazy_approach 的 geo_info）：
    contact_by＝A 全開夾爪沿接近方向往內推、第一個餘裕 < 0 的方塊（其他物體餘裕 3 cm，支撐物／桌子 5 mm）；
    backoff_by＝B 合爪 0→0.7 需要後退時決定後退量的方塊；
    attempts[].prep_by＝solve_d 決定退開距離的條件「部位↔方塊」或 'min'（＝沒有物體限制，用最小 APPROACH_D）。
  「其他物體」＝O 編號且 ≠ 目標、∉ 該次 supports。
  候選判定：too_wide → 寬度；no_ik → 夾取姿態 IK 無解（另記 contact_by／backoff_by 是否其他物體：被抬高才無解的可能）；
    no_contact_angle → 其他物體 ∈ {contact_by, backoff_by} 則「其他物體擋住」，否則「目標／支撐物／桌子」；
    prep_no_ik → prep_by 含其他物體則「其他物體」，'min' 則「純可達性」；
    cartesian_lift 等原紀錄無物體資訊 → 「未知（需重跑）」。
  place 失敗：attempts gate＝collision 的 objs；prep_no_ik 同上；其餘未知。
輸出 RESULT_blocker_feedback_B1.json（已存在 raise）＋印出。
"""
import json, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import summarize_range0p2 as SR   # noqa: E402
import summarize_pp_final_maxw1285 as PF   # noqa: E402
OUT = HERE / "RESULT_blocker_feedback_B1.json"
if OUT.exists():
    raise FileExistsError(OUT)
S = set(SR.S4350.read_text().split())
K = {k for k, t in SR.load("llm_label_plan_formal_gg_v5b").items() if t["scene"] in S}
pn = SR.load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2"); pm = SR.load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2_maxw1285")
if len(K) != 244 or set(pn) != K or sorted(k[:10] for k in pm) != sorted(PF.NEW):
    raise RuntimeError("題目不符")
T = {k: (pm[k] if k in pm else pn[k]) for k in K}


def others(labels, tgt, sup):
    out = set()
    for l in labels:
        if l is None or l == "min":
            continue
        o = l.split("↔")[-1]
        if o.startswith("O") and o[1:].isdigit() and o != tgt and int(o[1:]) not in sup:
            out.add(o)
    return sorted(out)


def cand_cls(c, tgt, sup):
    if c.get("skipped"):
        return "too_wide", []
    gi = c.get("geo_info") or {}
    ab = others([gi.get("contact_by"), gi.get("backoff_by")], tgt, sup)
    g = c.get("gate")
    if g == "no_ik":
        return ("no_ik(被其他物體抬高)" if ab else "no_ik(無其他物體)"), ab
    if g != "failed":
        return f"other_gate:{g}", ab
    at = c.get("attempts") or []
    if not at:
        raise RuntimeError(f"failed 但沒有 attempts：{c}")
    a = at[-1]; ga = a["gate"] if a["gate"] != "no_path" else f"no_path:{a.get('stage')}"
    if ga == "no_contact_angle":
        return ("no_contact_angle(其他物體)" if ab else "no_contact_angle(目標/支撐/桌)"), ab
    if ga == "no_path:prep_no_ik":
        pb = others([a.get("prep_by")], tgt, sup)
        return ("prep_no_ik(其他物體)" if pb else f"prep_no_ik(prep_by={a.get('prep_by')})"), pb
    return f"{ga}(未知)", []


rec, cc, rc = [], Counter(), Counter(); tasks_any, tasks_all = set(), set(); n_g = 0
for k, t in T.items():
    for o in t.get("oracle_llm", []):
        if o.get("cmd") != "grasp" or o.get("graspable") is not False:
            continue
        n_g += 1; tgt = f"O{o['target']}"; sup = set(o.get("supports") or [])
        cs = [cand_cls(c, tgt, sup) for c in o["candidates"]]
        for cl, _ in cs:
            cc[cl] += 1
        objs = sorted({x for _, ob in cs for x in ob})
        any_o = any(ob for _, ob in cs); all_o = all(ob for _, ob in cs) and len(cs) > 0
        unk = sum("未知" in cl for cl, _ in cs)
        r = "全部候選都有其他物體參與" if all_o else ("部分候選有其他物體參與" if any_o else ("無其他物體（含未知）" if unk else "無其他物體"))
        rc[r] += 1
        if any_o: tasks_any.add(k)
        if all_o: tasks_all.add(k)
        rec.append(dict(key=k[:10], scene=t["scene"], target=tgt, supports=sorted(sup), n_cand=len(cs), cands=[dict(cls=a, objs=b) for a, b in cs],
                        blockers=objs, record_class=r, n_unknown=unk))
pc = Counter(); prec = []; n_p = 0
for k, t in T.items():
    for o in t.get("oracle_llm", []):
        if o.get("cmd") != "place" or o.get("ok") is not False:
            continue
        n_p += 1; tgt = f"O{o.get('x', o.get('target'))}"
        at = o.get("attempts") or []
        if not at:
            cl = f"{o.get('gate')}(無 attempts)"; ob = []
            pc[cl] += 1
        for a in at:
            if a["gate"] == "collision":
                ob = sorted(x for x in a.get("objs", []) if x.startswith("O") and x != tgt); cl = "collision(其他物體)" if ob else "collision(無其他物體)"
            elif a.get("stage") == "prep_no_ik":
                ob = others([a.get("prep_by")], tgt, set()); cl = "prep_no_ik(其他物體)" if ob else f"prep_no_ik(prep_by={a.get('prep_by')})"
            else:
                ob = []; cl = f"{a['gate']}:{a.get('stage')}(未知)"
            pc[cl] += 1
        prec.append(dict(key=k[:10], scene=t["scene"], gate=o.get("gate"), attempts=[{kk: vv for kk, vv in a.items() if kk != "contacts"} for a in at]))
res = dict(script=str(Path(__file__).resolve()), spec="SPEC_blocker_feedback_stats.md §2-B（只讀部分）", n_tasks=len(T),
           grasp_fail_records=n_g, grasp_fail_tasks=len({r["key"] for r in rec}), candidate_classes=dict(cc), record_classes=dict(rc),
           tasks_any_other=len(tasks_any), tasks_all_other=len(tasks_all),
           blocker_named_in_feedback_grasp=0, place_fail_records=n_p, place_attempt_classes=dict(pc), grasp_records=rec, place_records=prec)
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in res.items() if k not in ("script", "grasp_records", "place_records")}, ensure_ascii=False, indent=1))
