#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""summarize_plans_geo.py — 彙總 plan_llava_geo.py 的 plans.json（按需 MoveIt 驗證版）；可附基準對照

只讀，不寫 data。使用者 2026-10-22 確認的規格：
  分母 = 全部題（每節點一個「拿起 O<i>」任務）；無解題（unsolvable，不呼叫 LLM）另列，並自可行率分母扣除。
  層（由 scene_graph.json 的 GT on 判定）：under = 有物體 on 在目標上；free = 沒被壓；ALL。
    （本版無視角，基準的 partial 層無對應 → 對照時基準 partial + free 併為 free。）
  第一輪可行 = rounds[0].check.feasible；6 次內可行 = 最後一輪 feasible。
  長度差 = 最終可行計畫 n_high − optimal_len（只在最終可行題上算；高階步數，不含 done）。
  不可行輪次原因：check.feedback 關鍵字，須唯一歸類，否則 raise。
  另計：raw 含 `\\_` 的輪數；oracle 呼叫 / MoveIt 檢查（LLM 側 oracle_llm、參考側 oracle_ref 分開合計）。
用法：llm_label/summarize_plans_geo.py --root llm_label_plan_stkb3_geo_ex2_plain [--baseline llm_label_plan_stkb3_sayplan]
"""
import argparse
import collections
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_perview"
CATS = [("JSON", "no non-empty JSON list"), ("format", "unknown target"), ("format", "step is not"),
        ("format", "is not allowed"), ("format", "destination must"), ("clear", "violates clear"),
        ("gripper_empty", "violates gripper_empty"), ("in_gripper", "violates in_gripper"),
        ("in_the_way", "is in the way of"), ("no_grasp", "from the robot's position"),
        ("repick_placed", "already placed"), ("not_hold_target", "does not hold the target"),
        ("no_done", "does not end with done"), ("done_position", "exactly once"),
        # 基準（plan_check_sayplan）回饋，對照用（同 summarize_plans.CATS）
        ("JSON", "not a non-empty JSON list"), ("JSON", "is not valid JSON"), ("accessible", "violates accessible"),
        ("open_midair", "violates open"), ("descend", "violates descend"), ("close", "violates close"),
        ("lift", "violates lift"), ("in_workspace", "violates in_workspace")]
LAYERS = ("under", "free", "ALL")


def cat(fb):
    hit = [c for c, k in CATS if k in fb]
    if len(hit) != 1:
        raise ValueError(f"回饋無法唯一歸類：{fb!r}")
    return hit[0]


def layer_of(sc, x):
    sg = json.loads((SG_ROOT / sc / "scene_graph.json").read_text())
    return "under" if any(sg["on"][z][x] for z in range(len(sg["nodes"]))) else "free"


def table(files, geo):
    S = {k: dict(n=0, uns=0, first=0, final=0, gap=[], rounds=[]) for k in LAYERS}
    fail, first_cat, extra = collections.Counter(), collections.Counter(), collections.Counter()
    for f in files:
        d = json.loads(f.read_text())
        for t in d["tasks"]:
            ly = layer_of(d["scene"], t["target"])
            for k in (ly, "ALL"):
                s = S[k]; s["n"] += 1
                if geo and t["unsolvable"]:
                    s["uns"] += 1; continue
                s["first"] += t["first_feasible"]; s["final"] += t["feasible"]; s["rounds"].append(t["n_rounds"])
                if t["feasible"]:
                    s["gap"].append(t["rounds"][-1]["check"]["n_high"] - t["optimal_len"])
            if geo and t["unsolvable"]:
                extra["oracle_ref"] += len(t["oracle_ref"]); extra["checks_ref"] += t["n_checks_ref"]; continue
            for i, r in enumerate(t["rounds"]):
                extra["rounds"] += 1; extra["bs_underscore"] += "\\_" in r["raw"]
                if not r["check"]["feasible"]:
                    c = cat(r["check"]["feedback"]); fail[c] += 1
                    if i == 0:
                        first_cat[(ly, c)] += 1
            if geo:
                extra["oracle_llm"] += len(t["oracle_llm"]); extra["checks_llm"] += t["n_checks_llm"]
                extra["oracle_ref"] += len(t["oracle_ref"]); extra["checks_ref"] += t["n_checks_ref"]
    return S, fail, first_cat, extra


def show(name, files, geo):
    S, fail, first_cat, extra = table(files, geo)
    print(f"\n### {name}（場景數 {len(files)}）")
    print("| 層 | 題數 | 無解 | 送 LLM | 第一輪可行 | 第一輪可行 % | 6 次內可行 | 6 次內可行 % | 平均生成次數 | 長度差分布(最終可行題) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in LAYERS:
        s = S[k]; m = s["n"] - s["uns"]
        pct = (lambda v: f"{100 * v / m:.1f}") if m else (lambda v: "—")
        print(f"| {k} | {s['n']} | {s['uns']} | {m} | {s['first']} | {pct(s['first'])} | {s['final']} | {pct(s['final'])} | "
              f"{sum(s['rounds']) / m:.2f} | {dict(sorted(collections.Counter(s['gap']).items()))} |" if m else
              f"| {k} | {s['n']} | {s['uns']} | 0 | — | — | — | — | — | — |")
    print("不可行輪次原因：", dict(fail.most_common()))
    print("第 1 輪不可行（層, 類別）：", dict(sorted(first_cat.items())))
    print("其他：", dict(extra))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--baseline")
    a = ap.parse_args()
    files = sorted((REPO / "data" / "eval" / a.root).glob("*/plans.json"))
    if not files:
        raise FileNotFoundError(f"{a.root}/*/plans.json 0 筆")
    show(a.root, files, True)
    if a.baseline:
        bf = sorted((REPO / "data" / "eval" / a.baseline).glob("*/plans.json"))
        scenes = {f.parent.name for f in files}
        bf = [f for f in bf if f.parent.name in scenes]
        if {f.parent.name for f in bf} != scenes:
            raise ValueError(f"基準缺場景：{sorted(scenes - {f.parent.name for f in bf})}")
        show(f"{a.baseline}（同場景；partial 併入 free）", bf, False)


if __name__ == "__main__":
    main()
