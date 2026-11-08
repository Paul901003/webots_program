"""範例 3 驗證：stkb3_scene0021 Put O2 on O0；失敗計畫 [pick O2, place O2 O0, done] 與正確計畫 [pick O1, place O1 table, pick O2, place O2 O0, done]。只印出。"""
import sys, json, time
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label")
import plan_check_g17 as PC
from pathlib import Path
SG = Path("/home/cho/webots_program_arm/data/eval/llm_label_sg_perview")
P = lambda x: {"action": "pick", "target": f"O{x}"}
Q = lambda x, d="table": {"action": "place", "target": f"O{x}", "destination": d}
D = {"action": "done"}
proc = PC.OracleProc()
try:
    home = proc.ask(cmd="home")["q"]
    sg, s0 = PC.load(SG / "stkb3_scene0021" / "scene_graph.json", home)
    print("nodes", [(n["id"], n["name"]) for n in sg["nodes"]], "on", sorted(s0[1]))
    for plan in ([P(0), Q(0, "O1"), D], [P(1), Q(1), P(0), Q(0, "O1"), D]):
        orc = PC.Oracle(proc, "stkb3_scene0021", len(sg["nodes"])); t = time.time()
        r = PC.check(plan, sg, s0, (0, 1), orc)
        print(json.dumps(plan), "→ feasible", r["feasible"], "kind", r["fail_kind"], "| fb:", r["feedback"], f"({time.time()-t:.1f}s)")
finally:
    proc.close()
