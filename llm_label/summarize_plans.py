#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""summarize_plans.py — 彙總 plan_llava.py 的 plans.json：可行率（依任務層）、計畫長度差、失敗原因類別

只讀，不寫 data。每題（= 每節點一個「拿起 O<i>」任務）：
  一次可行 = rounds[0].check.feasible；6 次內可行 = 最後一輪 feasible。
  任務層（由 scene_graph.json 判定，GT）：
    under   = 有物體 on 在目標上（最短 3 步）
    partial = 沒被壓，但 1–11 個視角有物體擋（最短 1 步，需選對視角）
    free    = 沒被壓，12 視角都沒被擋（最短 1 步）
  長度差 = 最終可行計畫長度 − optimal_len（只在最終可行的題上算）。長度單位隨檢查器：
    plan_check（舊）= 原子步數 n_atomic；plan_check_prim / plan_check_sayplan = 高階步數 n_high（不含 done），
    optimal_len 與之同單位（各自 BFS）。
  失敗原因類別：取每輪 check.feedback 的關鍵字（JSON/unknown/clear/accessible/gripper_empty/in_gripper/not hold target）。
用法：llm_label/summarize_plans.py [--root llm_label_plan_stkb3]
"""
import argparse
import collections
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_perview"
CATS = [("JSON", "not a non-empty JSON list"), ("JSON", "no non-empty JSON list"), ("JSON", "is not valid JSON"),
        ("format", "unknown"), ("format", "step is not"), ("format", "is not allowed"),
        ("format", "destination must"), ("clear", "violates clear"), ("accessible", "violates accessible"),
        ("gripper_empty", "violates gripper_empty"), ("in_gripper", "violates in_gripper"),
        ("not_hold_target", "does not hold the target"),
        # plan_check_prim / plan_check_sayplan（2026-10-12 加）
        ("open_midair", "violates open"), ("descend", "violates descend"), ("close", "violates close"),
        ("lift", "violates lift"), ("in_workspace", "violates in_workspace"),
        ("no_done", "does not end with done"), ("done_position", "exactly once")]


def cat(fb):
    hit = [c for c, k in CATS if k in fb]
    if len(hit) != 1:
        raise ValueError(f"回饋無法唯一歸類：{fb!r}")
    return hit[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="llm_label_plan_stkb3")
    a = ap.parse_args()
    files = sorted((REPO / "data" / "eval" / a.root).glob("*/plans.json"))
    if not files:
        raise FileNotFoundError(f"{a.root}/*/plans.json 0 筆")
    S = collections.defaultdict(lambda: dict(n=0, first=0, final=0, gap=[], rounds=[]))
    fail_cat = collections.Counter()
    first_cat = collections.Counter()
    for f in files:
        d = json.loads(f.read_text())
        sg = json.loads((SG_ROOT / d["scene"] / "scene_graph.json").read_text())
        N = len(sg["nodes"])
        for t in d["tasks"]:
            x = t["target"]
            nblk = sum(any(sg["blocks_access"][v][z][x] for z in range(N)) for v in sg["views"])
            layer = "under" if any(sg["on"][z][x] for z in range(N)) else ("partial" if nblk else "free")
            if layer != "under" and nblk == len(sg["views"]):
                raise ValueError(f"{d['scene']} O{x}: 沒被壓卻 12 視角全擋（規格未預期）")
            for k in (layer, "ALL"):
                s = S[k]
                s["n"] += 1; s["first"] += t["first_feasible"]; s["final"] += t["feasible"]
                s["rounds"].append(t["n_rounds"])
                if t["feasible"]:
                    ck = t["rounds"][-1]["check"]
                    s["gap"].append((ck["n_high"] if "n_high" in ck else ck["n_atomic"]) - t["optimal_len"])
            for i, r in enumerate(t["rounds"]):
                if not r["check"]["feasible"]:
                    c = cat(r["check"]["feedback"])
                    fail_cat[c] += 1
                    if i == 0:
                        first_cat[(layer, c)] += 1
    print(f"場景數 {len(files)}")
    print("| 層 | 題數 | 一次可行 | 一次可行 % | 6 次內可行 | 6 次內可行 % | 平均生成次數 | 長度差分布(最終可行題) |")
    print("|---|---|---|---|---|---|---|---|")
    for k in ("under", "partial", "free", "ALL"):
        s = S[k]
        if not s["n"]:
            continue
        print(f"| {k} | {s['n']} | {s['first']} | {100 * s['first'] / s['n']:.1f} | {s['final']} | "
              f"{100 * s['final'] / s['n']:.1f} | {sum(s['rounds']) / s['n']:.2f} | "
              f"{dict(sorted(collections.Counter(s['gap']).items()))} |")
    print("全部不可行輪次的原因類別：", dict(fail_cat.most_common()))
    print("第 1 輪不可行原因（層, 類別）：", dict(sorted(first_cat.items())))


if __name__ == "__main__":
    main()
