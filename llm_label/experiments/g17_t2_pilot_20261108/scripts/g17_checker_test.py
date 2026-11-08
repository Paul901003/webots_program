"""plan_check_g17 自我測試（stkb3_scene0004：O1 ontop_of O0；O2 扳手）。只印出。"""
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
    sg, s0 = PC.load(SG / "stkb3_scene0004" / "scene_graph.json", home)
    print("on", sorted(s0[1]))
    cases = [  # (計畫, 目標, 預期可行, 回饋需含)
        ([P(0), D], (0, 2), False, "pick(O0)(Failed because O1 is ontop_of O0)"),
        ([P(1), P(0), D], (0, 2), False, "pick(O0)(Failed because the gripper holds O1)"),
        ([P(2), Q(2, "O0"), D], (2, 0), False, "place(O2, O0)(Failed because O1 is ontop_of O0)"),
        ([Q(1), D], (1, 2), False, "the gripper holds nothing"),
        ([P(1), Q(1, "O1"), D], (1, 2), False, "destination must be"),
        ([P(1), Q(1, "O9"), D], (1, 2), False, "destination must be"),
        ([P(1), Q(1), D], (1, 0), False, "(Task: O1 is not ontop_of O0)"),
        ([P(1), Q(1), P(0), Q(0, "O1"), D], (0, 1), True, None),
    ]
    for plan, goal, exp, kw in cases:
        orc = PC.Oracle(proc, "stkb3_scene0004", 3); t = time.time()
        r = PC.check(plan, sg, s0, goal, orc)
        fb = r["feedback"] or ""
        ok = r["feasible"] == exp and (kw is None or kw in fb)
        print("OK " if ok else "BAD", json.dumps(plan), goal, r["feasible"], r["fail_kind"], fb, f"{time.time()-t:.1f}s",
              "軌跡步數", len(r["trajectory"] or []))
        if r["feasible"]:
            for st in r["trajectory"]:
                print("    ", st["action"], [(s["kind"], len(s.get("points", [])) if "points" in s else (s["finger_from"], s["finger_to"])) for s in st["segments"]])
            for lg in orc.log:
                if lg["cmd"] == "place": print("     place", lg["target"], lg["dest"], "ok", lg["ok"], "dd", [round(v, 4) for v in lg["dd"]], "err", lg.get("placed_err"))
except Exception:
    import traceback; traceback.print_exc()
finally:
    proc.close()
