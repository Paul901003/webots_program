#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""summarize_pp_final_maxw1285.py — P-P 正式數字（使用者 2026-12-08「1 用新數字」）＋失敗三類歸因。★ 新檔，只讀。
題目＝244 題（同 summarize_range0p2）。規劃：llm_label_plan_formal_pp_bbox_mpdp005_range0p2，其中 6 題換成 …_range0p2_maxw1285（SPEC_maxw_1285_pp_range0p2.md）。
物理：pp_mpdp005_range0p2_full_r0_report（扣掉那 6 題的舊列）＋ pp_mpdp005_range0p2_maxw1285_{first1,rest3}_r0_report。
結果分類＝summarize_range0p2.stage。上游判定＝upstream2：同 diag_exec_fail_p1.upstream（名詞全對 ∧ 計畫只用 rep 節點 ∧ goal_pred 換 GT＝(A,B)），
  唯一差別：計畫中不在 ids 的名字（symbolic／format 失敗才會有，如 under(cups)）不當節點、另記 bad_names（原函式遇到會 raise）。
三類（對每題失敗）：
  場景圖錯：upstream_ok＝False；
  LLM 規劃錯：upstream_ok＝True 且（規劃失敗 symbolic／format／goal_not_reached，或最後計畫沒有任何 pick/place）；
  執行失敗：upstream_ok＝True 且其餘（geo／geo_place／lift_fail／做完但 A 不在 B 上）。
輸出 RESULT_pp_final_maxw1285.md（已存在 raise）。
"""
import datetime
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
import summarize_range0p2 as SR   # noqa: E402
import diag_exec_fail_p1 as P1    # noqa: E402

OUT = HERE / "RESULT_pp_final_maxw1285.md"
NEW = ["8504d33ea1", "0ce2f0cf64", "18ef7c166f", "0b50cc6bd5", "17a7ea1c3b", "011713b4b0"]


def upstream2(t, nm, names):
    items = names.get(t["key"])
    if items is None:
        raise RuntimeError(f"{t['key'][:10]} 沒有 names.json 紀錄")
    names_ok = all(x["correct"] for x in items); used, bad = set(), []
    for stp in t["rounds"][-1]["plan"] or []:
        for f in ("target", "destination"):
            v = stp.get(f)
            if v is not None and v != "table":
                if v in t["ids"]:
                    used.add(t["ids"].index(v))
                else:
                    bad.append(v)
    plan_all_rep = all(nm[i][1] == "rep" for i in used)
    gp = t.get("goal_pred")
    goal_ok = bool(gp) and None not in gp and all(nm[i][1] == "rep" for i in gp) and (nm[gp[0]][0], nm[gp[1]][0]) == (t["name_a"], t["name_b"])
    return dict(names_ok=names_ok, names_wrong=[f"{x['noun']}→{x['node_obj']}({x['node_role']})" for x in items if not x["correct"]],
                plan_all_rep=plan_all_rep, goal_ok=goal_ok, bad_names=bad, upstream_ok=names_ok and plan_all_rep and goal_ok)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    S = set(SR.S4350.read_text().split())
    K = {k for k, t in SR.load("llm_label_plan_formal_gg_v5b").items() if t["scene"] in S}
    pn = SR.load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2"); pm = SR.load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2_maxw1285")
    if len(K) != 244 or set(pn) != K or sorted(k[:10] for k in pm) != sorted(NEW):
        raise RuntimeError("題目不符")
    T = {k: (pm[k] if k in pm else pn[k]) for k in K}
    ph = {k: v for k, v in SR.phys("pp_mpdp005_range0p2_full_r0_report.json").items() if k not in pm}
    for k, v in SR.phys("pp_mpdp005_range0p2_maxw1285_first1_r0_report.json", "pp_mpdp005_range0p2_maxw1285_rest3_r0_report.json").items():
        if k in ph or k not in pm:
            raise RuntimeError(f"物理列不符 {k[:10]}")
        ph[k] = v
    st = {k: SR.stage(T[k], ph) for k in K}
    names = {}
    for f in (P1.EV / f"llm_label_clipnames_bbox_{P1.TAG}").glob("*/names.json"):
        for x in json.loads(f.read_text())["tasks"]:
            names[x["key"]] = x["items"]
    rows, nmc = [], {}
    for k in sorted(K, key=lambda k: (T[k]["scene"], k)):
        if st[k] == "成功":
            continue
        t = T[k]; nm = nmc.setdefault(t["scene"], P1.nodemap(t["scene"])); u = upstream2(t, nm, names)
        acts = [s for s in (t["rounds"][-1]["plan"] or []) if s.get("action") in ("pick", "place")]
        if not u["upstream_ok"]:
            cat = "場景圖錯"
        elif st[k] in ("規劃失敗：symbolic", "規劃失敗：format", "規劃失敗：goal_not_reached") or not acts:
            cat = "LLM 規劃錯"
        else:
            cat = "執行失敗"
        why = [] if u["upstream_ok"] else (["名詞錯"] if not u["names_ok"] else []) + (["計畫用到非 rep 節點"] if not u["plan_all_rep"] else []) + (["目標判定錯"] if not u["goal_ok"] else [])
        rows.append(dict(scene=t["scene"], key=k[:10], type=t["type"], outcome=st[k], cat=cat, why="、".join(why), names_wrong="；".join(u["names_wrong"]),
                         new="是" if k in pm else "", bad="、".join(u["bad_names"])))
    n_ok = sum(v == "成功" for v in st.values())
    C = Counter(r["cat"] for r in rows); CO = Counter((r["cat"], r["outcome"]) for r in rows); W = Counter(r["why"] for r in rows if r["cat"] == "場景圖錯")
    L = [f"# RESULT：P-P 正式數字（夾取寬度上限 12.85 cm）與失敗三類歸因（2026-12-08）", "",
         f"程式：summarize_pp_final_maxw1285.py（{datetime.datetime.now().isoformat(timespec='seconds')}）。分母 244 題；物理各 1 輪。",
         "- 238 題沿用 range0p2；6 題換成 maxw1285 重跑結果（RESULT_maxw1285_pp_range0p2.md）。",
         "- 三類規則見程式 docstring。上游判定＝diag_exec_fail_p1.upstream。「執行失敗」含路徑找不到（geo／geo_place），其中有的源自預測形狀（例：wood_block 偏寬，已因上限改 12.85 解掉 3 題）；本表不另拆形狀。",
         "- ⚠ 與對話中先前口頭給的 55／9／34（以 range0p2 146 題計）規則不同、未存檔，不可直接相比。", "",
         f"## 總表", "", "| 項目 | 題數 |", "|---|---|", f"| 成功 | {n_ok} |"]
    for c in ("場景圖錯", "LLM 規劃錯", "執行失敗"):
        L.append(f"| {c} | {C[c]} |")
    L += [f"| 合計 | {n_ok + len(rows)} |", "", "## 三類 × 結果", "", "| 三類 | 結果 | 題數 |", "|---|---|---|"]
    for (c, o), n in sorted(CO.items()):
        L.append(f"| {c} | {o} | {n} |")
    L += ["", "## 場景圖錯的細項（可複選，依組合計）", "", "| 錯在哪 | 題數 |", "|---|---|"] + [f"| {w} | {n} |" for w, n in sorted(W.items(), key=lambda x: -x[1])]
    L += ["", "## 失敗逐題", "", "| 場 | key | 題型 | 結果 | 三類 | 場景圖錯在哪 | 名詞錯 | 計畫中不合法的名字 | maxw1285 換過 |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['scene']} | {r['key']} | {r['type']} | {r['outcome']} | {r['cat']} | {r['why'] or '—'} | {r['names_wrong'] or '—'} | {r['bad'] or '—'} | {r['new'] or '—'} |" for r in rows]
    OUT.write_text("\n".join(L) + "\n")
    print("成功", n_ok, dict(C)); print(dict(CO)); print(dict(W))


if __name__ == "__main__":
    main()
