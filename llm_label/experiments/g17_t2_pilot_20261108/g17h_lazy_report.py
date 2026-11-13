#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""g17h_lazy_report.py — 彙整 g17h_lazy 篩題（候選依 θ 由正上方往斜排序）（data/eval/llm_label_tasks_t2_g17h_lazy_feasible/tasks.json），與 g17c、g17e 逐題比對（只讀，印表）。
表 1 依條件／組別／動作數：可行/排除（g17c、g17e、g17h）。
表 2 排除原因：第一個失敗步驟＋回饋；pick 失敗另列真實關卡（cand_gates：每個候選×±a 的關卡與各 IK 解停在哪）。
表 3 g17c→g17h、g17e→g17h 轉移。
表 4 選中夾法：一邊/兩邊指墊、MoveIt 對照（moveit_check）。
"""
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
E = REPO / "data" / "eval"
G = json.loads((E / "llm_label_tasks_t2_g17h_lazy_feasible/tasks.json").read_text())
Gg = json.loads((E / "llm_label_tasks_t2_g17g_feasible/tasks.json").read_text())
C = json.loads((E / "llm_label_tasks_t2_g17c_feasible/tasks.json").read_text())
Ee = json.loads((E / "llm_label_tasks_t2_g17e_feasible/tasks.json").read_text())
key = lambda t: (t["scene"], t["a"], t["b"])
feas = {n: {key(t) for t in D["tasks"]} for n, D in (("c", C), ("e", Ee), ("gg", Gg), ("g", G))}
allt = G["tasks"] + G["excluded"]
print("meta", json.dumps({k: G["build_meta"][k] for k in ("n_source", "n_feasible", "n_excluded", "t_total")}, ensure_ascii=False))
grp = lambda t: t["scene"].split("_")[0]
nact = lambda t: len(t["ref_plan"]) - 1
for name, f in (("條件", lambda t: t["condition"]), ("組別", grp), ("動作數", nact)):
    print(f"\n表1 依{name}（g17c 可行/排除 | g17e | g17g | g17h | 合計）")
    for v in sorted({f(t) for t in allt}, key=str):
        ts = [t for t in allt if f(t) == v]
        row = [f"{sum(key(t) in feas[n] for t in ts)}/{sum(key(t) not in feas[n] for t in ts)}" for n in ("c", "e", "gg", "g")]
        print(f"  {v}\t" + "\t".join(row) + f"\t{len(ts)}")


def first_fail(t):
    rc = t["ref_check"]; st = t["ref_plan"][rc["fail_step"]]
    fb = rc["feedback"]; why = fb.split("(Failed because ")[1].split(")")[0] if "(Failed because " in fb else fb
    step = "pick" if st["action"] == "pick" else f"place→{'table' if st['destination'] == 'table' else '物體'}"
    return step, why


print("\n表2a g17h 排除原因（第一個失敗步驟＋回饋）")
[print(f"  {v}\t{k[0]}\t{k[1]}") for k, v in Counter(first_fail(t) for t in G["excluded"]).most_common()]
pg = Counter()
for t in G["excluded"]:
    st = t["oracle_steps"][t["ref_check"]["fail_step"]]
    if st["cmd"] != "grasp":
        continue
    sig = []
    for c in st["cand_gates"]:
        if c["gate"] == "skipped":
            sig.append(f"{c['axis']}:過寬跳過"); continue
        at = sorted(set(c["attempts"])) or [c["gate"]]
        sg_ = "" if c["sign"] is None else f"{c['sign']:+d}"; sig.append(f"{c['axis']}{sg_}:" + ("|".join(at) if c["gate"] == "failed" else c["gate"]))
    pg[" ; ".join(sorted(set(sig)))] += 1
print("表2b pick 失敗的真實關卡（每題各候選×±a；同題相同者合併）")
[print(f"  {v}\t{k}") for k, v in pg.most_common()]
print("\n表3 轉移")
for a in ("c", "e", "gg"):
    gk = {key(t) for t in allt}
    tr = Counter((key(t) in feas[a], key(t) in feas["g"]) for t in allt)
    print(f"  g17{a[0] if a != 'gg' else 'g'}→g17h：兩者可行 {tr[(True, True)]}、兩者排除 {tr[(False, False)]}、{a}可行→g排除 {tr[(True, False)]}、{a}排除→g可行 {tr[(False, True)]}")
lost = [t for t in G["excluded"] if key(t) in feas["c"]]
print(f"  g17c 可行→g17h 排除 {len(lost)} 題的 g17h 原因：")
[print(f"    {v}\t{k[0]}\t{k[1]}") for k, v in Counter(first_fail(t) for t in lost).most_common()]
np_, mv, n = Counter(), Counter(), 0
for t in allt:
    for s in t["oracle_steps"]:
        if s["cmd"] == "grasp" and s.get("graspable"):
            n += 1; np_[s["n_pads"]] += 1
            for m in s["moveit_check"]:
                mv[("finger0" if m["finger"] == 0 else "fc−0.002", m["valid"],
                    tuple(sorted({l for c in m["contacts"] for l in c[:2] if not l.startswith("O") and l != "table_link"})))] += 1
print(f"\n表4 成功夾取 {n} 次：指墊 {dict(np_)}（1＝一邊、2＝兩邊）")
[print(f"  {v}\t{k}") for k, v in sorted(mv.items(), key=lambda x: -x[1])]
th = Counter()
for t in allt:
    for s in t["oracle_steps"]:
        if s["cmd"] == "grasp" and s.get("graspable"):
            th[s["theta"]] += 1
print("\n表5 成功夾取的 θ 分布", dict(sorted(th.items(), reverse=True)))
pf = Counter()
for t in G["excluded"]:
    st = t["oracle_steps"][t["ref_check"]["fail_step"]]
    if st["cmd"] == "place":
        pv = t["oracle_steps"][t["ref_check"]["fail_step"] - 1]
        pf[(pv.get("theta"), first_fail(t)[1])] += 1
print("表6 place 失敗：前一步夾取 θ × 回饋"); [print(f"  {v}\t{k}") for k, v in pf.most_common()]
