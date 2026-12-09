#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""summarize_range0p2.py — G-G 與 P-P（mpdp005），原版 vs RRTConnect range 0.2 重算，同 244 題（2026-12-07）。★ 新檔，只讀。
stage 規則＝summarize_pp_llm_bbox_mpdp005.stage（照抄）。原版物理：G-G gg_v5b_full_r0；P-P pp_bbox_mpdp005_full_r0 ∪ pp_bbox_mpdp005_finalexec_r0。
range 0.2：G-G plan_formal_gg_v5b_range_replay.py → llm_label_plan_formal_gg_v5b_range0p2_all（＋_mismatch：需重問 LLM，另列）＋gg_range0p2_full_r0；
  P-P plan_formal_pp_bbox_range_replay.py → llm_label_plan_formal_pp_bbox_mpdp005_range0p2 ＋pp_mpdp005_range0p2_full_r0（phys_llm_v5c2_rep_lastexec：最後計畫可執行即送，200 題）。
輸出 RESULT_range0p2.md（已存在 raise）。"""
import datetime
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV = HERE.parents[2] / "data" / "eval"
RUNS = HERE / "phys_llm_v5c_runs"
S4350 = Path("/home/cho/webots_program/srp/stage5_gnn/scenes_mk_4350.txt")
MIS = "重算不一致（需重問 LLM）"


def stage(t, ph):
    if t["key"] in ph:
        x = ph[t["key"]]
        if x["success"]: return "成功"
        return "物理：沒做完（" + str(x["stop"]) + "）" if not x["completed"] else "物理：做完但 A 不在 B 上"
    if t.get("stage") == "planned_goal_unresolved" and t["rounds"][-1]["executable"]:
        raise RuntimeError("送物理卻沒有物理結果")
    if t["correct"]:
        raise RuntimeError(f"{t['key'][:10]} 規劃正確卻沒有物理結果")
    return "規劃失敗：" + str(t["rounds"][-1]["check_o"].get("fail_kind"))


def load(root):
    out = {}
    for f in (EV / root).glob("*/*.json"):
        t = json.loads(f.read_text())["task"]; out[t["key"]] = t
    return out


def phys(*reps):
    ph = {}
    for rep in reps:
        for x in json.loads((RUNS / rep).read_text())["rows"]:
            if x["key"] in ph:
                raise RuntimeError(f"重複 {x['key'][:10]}")
            ph[x["key"]] = x
    return ph


def main():
    out = HERE / "RESULT_range0p2.md"
    if out.exists():
        raise FileExistsError(out)
    S = set(S4350.read_text().split())
    K = {k for k, t in load("llm_label_plan_formal_gg_v5b").items() if t["scene"] in S}
    if len(K) != 244:
        raise RuntimeError(len(K))
    R = {}
    go = load("llm_label_plan_formal_gg_v5b"); R["G-G 原版"] = {k: stage(go[k], phys("gg_v5b_full_r0_report.json")) for k in K}
    gn, gm = load("llm_label_plan_formal_gg_v5b_range0p2_all"), load("llm_label_plan_formal_gg_v5b_range0p2_all_mismatch")
    if set(gn) | set(gm) != K or set(gn) & set(gm):
        raise RuntimeError("G-G range0.2 題目不符")
    pg = phys("gg_range0p2_full_r0_report.json")
    R["G-G range 0.2"] = {k: (MIS if k in gm else stage(gn[k], pg)) for k in K}
    po = load("llm_label_plan_formal_pp_bbox_mpdp005")
    R["P-P 原版"] = {k: stage(po[k], phys("pp_bbox_mpdp005_full_r0_report.json", "pp_bbox_mpdp005_finalexec_r0_report.json")) for k in K}
    pn = load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2")
    if set(pn) != K or (EV / "llm_label_plan_formal_pp_bbox_mpdp005_range0p2_mismatch").exists():
        raise RuntimeError("P-P range0.2 題目不符或有不一致")
    pp = phys("pp_mpdp005_range0p2_full_r0_report.json")
    if {k for k in K if pn[k]["rounds"][-1]["executable"]} != set(pp):
        raise RuntimeError("P-P 最後可執行 ≠ 有物理結果")
    R["P-P range 0.2"] = {k: stage(pn[k], pp) for k in K}
    G = list(R)
    cats = sorted({c for g in G for c in R[g].values()}, key=lambda c: (c != "成功", c))
    L = ["# RESULT：RRTConnect range 0.2 重算，G-G 與 P-P（mpdp005），同 244 題（物理各 1 輪；2026-12-07）", "",
         f"程式：summarize_range0p2.py（{datetime.datetime.now().isoformat(timespec='seconds')}）。",
         "- 原版 RRTConnect range 未設（OMPL 自動 0.2×69.1＝13.8 rad）；range 0.2 取自使用者提供的實務範圍 0.1–0.3 rad 中間值（無文獻來源）。",
         "- range 0.2 不重問 LLM：原紀錄每輪計畫在 range 0.2 的 move_group 下重算，每輪可執行／正確／回饋文字（及 P-P 停止規則）與原紀錄逐字相同才沿用（plan_formal_gg_v5b_range_replay.py、plan_formal_pp_bbox_range_replay.py）。",
         "- G-G 物理只送正確題（同原規則）；P-P 物理送最後交出的計畫可執行的題（200 題，同原版 full＋finalexec 合計）。",
         "- 限制：RRT 隨機；未用原 range 重算對照，差異不可全歸因於 range。P-P occb6_scene0208 第一次重算第 1 輪 RRT 找不到路、第二次找到（同設定），即為隨機性實例。", "",
         "## 1. 各段結果（分母 244）", "", "| 結果 | " + " | ".join(G) + " |", "|---|" + "---|" * len(G)]
    for c in cats:
        L.append(f"| {c} | " + " | ".join(str(sum(v == c for v in R[g].values())) for g in G) + " |")
    L.append("| 合計 | " + " | ".join(str(len(R[g])) for g in G) + " |")
    T = {**go}
    for a, b in (("G-G 原版", "G-G range 0.2"), ("P-P 原版", "P-P range 0.2")):
        L += ["", f"## {a} → {b} 結果改變的題", "", "| 場景 | key | 原版 | range 0.2 |", "|---|---|---|---|"]
        ch = [k for k in sorted(K, key=lambda k: T[k]["scene"]) if R[a][k] != R[b][k]]
        L += [f"| {T[k]['scene']} | {k[:16]} | {R[a][k]} | {R[b][k]} |" for k in ch] or ["| （無） | | | |"]
    ok = {g: {k for k in K if R[g][k] == "成功"} for g in G}
    L += ["", "## G-G range 0.2 成敗 × P-P range 0.2 成敗（分母 244）", "", "| | P-P 成功 | P-P 失敗 | 合計 |", "|---|---|---|---|"]
    for lab, gs in (("G-G 成功", ok["G-G range 0.2"]), ("G-G 失敗", K - ok["G-G range 0.2"])):
        L.append(f"| {lab} | {len(gs & ok['P-P range 0.2'])} | {len(gs - ok['P-P range 0.2'])} | {len(gs)} |")
    L.append(f"| 合計 | {len(ok['P-P range 0.2'])} | {len(K - ok['P-P range 0.2'])} | 244 |")
    out.write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
