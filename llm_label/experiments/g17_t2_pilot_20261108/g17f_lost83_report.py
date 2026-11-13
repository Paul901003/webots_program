#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""g17f_lost83_report.py — 彙整 g17f_lost83.py 的 result.json（只讀，印表）。
表 1：83 題 g17f 可行數，依失敗步驟/回饋分組。
表 2：失敗的 pick：候選（×±a）結果統計——幾何不合格關卡 / 合格但 IK 無解 / 有 IK 但每個解停在哪（手臂碰撞物體、no_path 階段）。
表 3：選中夾法的 MoveIt 對照（moveit_check：finger 0 與 fc−0.002 是否 valid、碰到什麼）。
表 4：place 失敗：前一個 pick 選中夾法（axis, θ）。
"""
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
R = json.loads((REPO / "data/eval/llm_label_g17f_lost83/result.json").read_text())
T = R["tasks"]
print("meta", json.dumps(R["build_meta"], ensure_ascii=False))
fb = Counter()
for t in T.values():
    if t["feasible"]:
        fb[("可行", "")] += 1; continue
    L = t["log"][t["fail_step"]]
    why = t["feedback"].split("(Failed because ")[1].split(")")[0] if "(Failed because " in t["feedback"] else t["feedback"]
    fb[(L["cmd"] if L["cmd"] != "place" else f"place→{'table' if L.get('dest') == 'table' else '物體'}", why)] += 1
print("\n表1 83 題結果"); [print(f"  {v}\t{k[0]}\t{k[1]}") for k, v in fb.most_common()]
cg, ag, aobj = Counter(), Counter(), Counter()
for t in T.values():
    if t["feasible"]:
        continue
    L = t["log"][t["fail_step"]]
    if L["cmd"] != "grasp":
        continue
    for c in L["candidates"]:
        if c.get("skipped"):
            cg["skipped(>12cm)"] += 1; continue
        if c["gate"] == "failed" and c["attempts"] and c["attempts"][0]["gate"] in ("no_free_depth", "no_overlap", "non_pad_contact", "no_contact", "too_wide_at_pads") or \
                (c["gate"] == "failed" and len(c["attempts"]) == 1 and "link" in c["attempts"][0]):
            cg["幾何:" + c["attempts"][0]["gate"]] += 1; continue
        cg[c["gate"]] += 1
        for a in c.get("attempts", []):
            ag[a["gate"] if a["gate"] != "no_path" else "no_path:" + a.get("stage", "?")] += 1
            if a["gate"] == "collision":
                aobj.update(a.get("objs", []))
print("\n表2a 失敗 pick 的候選（×±a）結果"); [print(f"  {v}\t{k}") for k, v in cg.most_common()]
print("表2b 有 IK 的候選，每個 IK 解停在哪"); [print(f"  {v}\t{k}") for k, v in ag.most_common()]
print("表2c 手臂碰到的對象（IK 解數）"); [print(f"  {v}\t{k}") for k, v in aobj.most_common()]
mv, n = Counter(), 0
for t in T.values():
    for L in t["log"]:
        if L["cmd"] == "grasp" and L.get("chosen"):
            n += 1
            for m in L["chosen"]["moveit_check"]:
                key = "finger0" if m["finger"] == 0 else "fc−0.002"
                mv[(key, m["valid"], tuple(sorted({tuple(c[:2]) for c in m["contacts"]})))] += 1
print(f"\n表3 選中夾法 MoveIt 對照（{n} 次夾取）"); [print(f"  {v}\t{k}") for k, v in sorted(mv.items(), key=lambda x: -x[1])]
t4 = Counter()
for t in T.values():
    if t["feasible"]:
        continue
    L = t["log"][t["fail_step"]]
    if L["cmd"] != "place":
        continue
    ch = t["log"][t["fail_step"] - 1]["chosen"]
    t4[(f"{ch['axis']} θ{int(ch['theta'])}", t["feedback"].split("(Failed because ")[1].split(")")[0])] += 1
print("\n表4 place 失敗：前一個 pick 選中夾法"); [print(f"  {v}\t{k}") for k, v in t4.most_common()]
