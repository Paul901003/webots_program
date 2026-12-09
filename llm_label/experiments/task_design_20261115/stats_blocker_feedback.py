#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""stats_blocker_feedback.py — SPEC_blocker_feedback_stats.md §2-A（使用者 2026-12-09「都跑」）。★ 新檔，只讀。
244 題＝range0p2 238＋maxw1285 6（合併方式同 summarize_pp_final_maxw1285.main，含同樣斷言）。
統計：(1) 每輪幾何失敗（geo／geo_place）回饋原因句（分母＝全部輪、幾何失敗輪；另列題數）；(2) 每題最後一輪 fail_kind；
(3) 不可夾 grasp 紀錄的 cand_outcomes／attempt_gates／collision_objs；(4) 回饋點名物體的輪 → 下一輪計畫第一個 pick 是否為被點名物體。
輸出 RESULT_blocker_feedback_A.json（已存在 raise）＋印出。
"""
import json, re, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import summarize_range0p2 as SR   # noqa: E402
import summarize_pp_final_maxw1285 as PF   # noqa: E402
OUT = HERE / "RESULT_blocker_feedback_A.json"
if OUT.exists():
    raise FileExistsError(OUT)
S = set(SR.S4350.read_text().split())
K = {k for k, t in SR.load("llm_label_plan_formal_gg_v5b").items() if t["scene"] in S}
pn = SR.load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2"); pm = SR.load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2_maxw1285")
if len(K) != 244 or set(pn) != K or sorted(k[:10] for k in pm) != sorted(PF.NEW):
    raise RuntimeError("題目不符")
T = {k: (pm[k] if k in pm else pn[k]) for k in K}
RE = re.compile(r"(pick|place)\(([^)]*)\)\(Failed because ([^)]*)\)|(pick|place)\(([^)]*)\)\(Failed\)")
n_rounds = 0; geo_rounds = Counter(); reason = Counter(); reason_tasks = {}; last = Counter(); named = []
og_out, og_gate, og_cobj = Counter(), Counter(), Counter(); n_ung = 0; ung_tasks = set()
for k, t in T.items():
    R = t.get("rounds", [])
    for i, r in enumerate(R):
        n_rounds += 1; ck = r.get("check_o") or {}; fk = ck.get("fail_kind")
        if fk in ("geo", "geo_place"):
            geo_rounds[fk] += 1
            m = re.search(r"Failed because ([^)]*)\)", ck.get("feedback", "")); why = m.group(1) if m else "(Failed)"
            reason[(fk, why)] += 1; reason_tasks.setdefault((fk, why), set()).add(k)
            mo = re.search(r"in collision with object ([O0-9, ]+)", why)
            if mo:
                objs = [s.strip() for s in mo.group(1).split(",")]
                nxt = R[i + 1]["check_o"] if i + 1 < len(R) else None
                nplan = (R[i + 1].get("plan") if i + 1 < len(R) else None) or []
                first_pick = next((a.get("target") for a in nplan if isinstance(a, dict) and a.get("action") == "pick"), None)
                named.append(dict(key=k[:10], scene=t["scene"], round=i + 1, kind=fk, feedback=why, named=objs, next_round_exists=nxt is not None,
                                  next_plan=nplan, next_first_pick=first_pick, next_fail_kind=(nxt or {}).get("fail_kind")))
    if R:
        last[(R[-1].get("check_o") or {}).get("fail_kind") or ("ok" if R[-1].get("executable") else "none")] += 1
    for o in t.get("oracle_llm", []):
        if o.get("cmd") == "grasp" and o.get("graspable") is False:
            n_ung += 1; ung_tasks.add(k); s = o["summary"]
            og_out.update(s.get("cand_outcomes", {})); og_gate.update(s.get("attempt_gates", {})); og_cobj.update(s.get("collision_objs", {}))
res = dict(script=str(Path(__file__).resolve()), spec="SPEC_blocker_feedback_stats.md §2-A", n_tasks=len(T), n_rounds=n_rounds,
           geo_rounds=dict(geo_rounds),
           reasons=[dict(kind=a, reason=b, rounds=v, tasks=len(reason_tasks[(a, b)])) for (a, b), v in reason.most_common()],
           last_round_fail_kind=dict(last), ungraspable_records=n_ung, ungraspable_tasks=len(ung_tasks),
           cand_outcomes=dict(og_out), attempt_gates=dict(og_gate), collision_objs=dict(og_cobj), named_rounds=named)
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "script"}, ensure_ascii=False, indent=1))
