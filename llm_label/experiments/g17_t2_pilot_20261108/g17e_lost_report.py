#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""g17e_lost_report.py — 彙整 g17e_lost_diag.py 的 replay.json / geom.json（只讀，印表）。
表 1：g17e 失敗 pick 的每個候選最終結果、每個 IK 解停在哪一關（含回饋文字不顯示的 no_contact / non_pad_contact / robot_contact / collision_target）。
表 2：同一步 g17c 選中的夾法 vs g17e 候選。
表 3（bbox）：每個 g17e 候選 bbox 面積 vs 真實網格截面面積、bbox 入口比真實表面多出的距離，依候選失敗關卡分組。
表 4：place 失敗的題，g17c / g17e 在前一個 pick（同一物體）選中的夾法。
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
D = REPO / "data" / "eval" / "llm_label_g17e_lost_diag"


def cand_final(r):
    """候選最終關卡：ok/skipped/no_grasp_height/no_ik，failed 的話取最後一個 IK 解的關卡。"""
    if r.get("skipped"):
        return "too_wide(skipped)"
    if r["gate"] in ("failed",) and r.get("attempts"):
        return "failed:" + Counter(a["gate"] if a["gate"] != "no_path" else "no_path:" + a.get("stage", "?") for a in r["attempts"]).most_common(1)[0][0]
    return r["gate"]


def main():
    R = json.loads((D / "replay.json").read_text())
    G = json.loads((D / "geom.json").read_text())["tasks"] if (D / "geom.json").exists() else {}
    m = R["build_meta"]
    print("meta:", json.dumps({k: m[k] for k in ("n", "e_feedback_mismatch", "c_not_feasible_on_replay", "t_total")}, ensure_ascii=False))
    picks = {k: r for k, r in R["tasks"].items() if r["e"]["log"][r["e"]["fail_step"]]["cmd"] == "grasp"}
    places = {k: r for k, r in R["tasks"].items() if k not in picks}
    print(f"pick 失敗 {len(picks)} 題、place 失敗 {len(places)} 題")
    # 表 1
    co, ag = Counter(), Counter()
    for k, r in picks.items():
        L = r["e"]["log"][r["e"]["fail_step"]]
        for c in L["candidates"]:
            co[cand_final(c)] += 1
            for a in c.get("attempts", []):
                ag[a["gate"] if a["gate"] != "no_path" else "no_path:" + a.get("stage", "?")] += 1
    print("\n表1a 候選最終結果（44 題所有候選）"); [print(f"  {k}\t{v}") for k, v in co.most_common()]
    print("表1b IK 解關卡（所有 attempts，含上抬重試前的 closing_contact）"); [print(f"  {k}\t{v}") for k, v in ag.most_common()]
    # 每題主因
    per = Counter()
    for k, r in picks.items():
        L = r["e"]["log"][r["e"]["fail_step"]]
        per[tuple(sorted({cand_final(c) for c in L["candidates"]}))] += 1
    print("表1c 每題候選結果組合"); [print(f"  {v}\t{' | '.join(k)}") for k, v in per.most_common()]
    # 表 2
    print("\n表2 g17c 同一步選中夾法（axis,θ,h）→ g17e 該候選的結果")
    t2 = Counter()
    for k, r in picks.items():
        fs = r["e"]["fail_step"]; Lc = r["c"]["log"][fs]; Le = r["e"]["log"][fs]
        if Lc["cmd"] != "grasp" or Lc["target"] != Le["target"]:
            t2["(對不上)"] += 1; continue
        ch = Lc["chosen"]
        hit = [c for c in Le["candidates"] if not c.get("skipped") and c["axis"] == ch["axis"] and c["theta"] == ch["theta"] and c["h_sign"] == ch["h_sign"]]
        same_q = Lc["q"] == Le["q"]
        t2[(f"θ{ch['theta']}", cand_final(hit[0]) if hit else "無此候選", "起始q同" if same_q else "起始q不同")] += 1
    [print(f"  {v}\t{k}") for k, v in t2.most_common()]
    # 表 3
    if G:
        grp = defaultdict(list)
        for k, g in G.items():
            Le = picks[k]["e"]["log"][picks[k]["e"]["fail_step"]]
            res = {(c["axis"], c.get("theta"), c.get("h_sign")): c for c in Le["candidates"]}
            for c in g["cands"]:
                if c.get("skipped"):
                    continue
                f = cand_final(res[(c["axis"], c["theta"], c["h_sign"])])
                grp[f].append(c)
        print("\n表3 bbox vs 真實網格（每個候選；面積 cm²，距離 mm）")
        print("  結果\t候選數\tbbox面積中位\t真實面積中位\t真實=0 的數\t入口多出(bbox−mesh)中位\t最大")
        for f, L in sorted(grp.items(), key=lambda t: -len(t[1])):
            ab = np.median([c["area_bbox"] for c in L]) * 1e4; ar = np.median([c["real_area"] for c in L]) * 1e4
            z = sum(c["real_area"] < 1e-6 for c in L)
            dd = [(c["dc_bbox"] - c["dc_mesh"]) * 1e3 for c in L if c["dc_mesh"] is not None]
            print(f"  {f}\t{len(L)}\t{ab:.2f}\t{ar:.2f}\t{z}\t{np.median(dd):.1f}\t{max(dd):.1f}")
        print("\n表3b 每題目標物")
        for k, g in G.items():
            print(f"  {k}\tO{g['target']}\t{g['name']}\tbbox {np.round(np.array(g['bbox_ext']) * 100, 1).tolist()} cm\t體積/bbox {g['vol_ratio'] and round(g['vol_ratio'], 2)}")
    # 表 4
    print("\n表4 place 失敗：前一個 pick（同物體）選中夾法 g17c vs g17e")
    t4 = Counter()
    for k, r in places.items():
        fs = r["e"]["fail_step"]
        ce, cc = r["e"]["log"][fs - 1]["chosen"], r["c"]["log"][fs - 1]["chosen"]
        t4[(f"c:{cc['axis']},θ{cc['theta']}", f"e:{ce['axis']},θ{ce['theta']}", r["e"]["feedback"].split("Failed because ")[-1].split(")")[0])] += 1
    [print(f"  {v}\t{k}") for k, v in t4.most_common()]


if __name__ == "__main__":
    main()
