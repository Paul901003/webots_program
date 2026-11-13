#!/home/cho/.pyenv/versions/llava/bin/python3
"""g17d_smoke.py — g17d（g17c 放置區＋合爪後指墊頂端＝質心）冒煙測試：stkb3_scene0015 O0→O1（A_under_B；g17 試跑參考解可行、g17b 誤判不可行）、
stkb3_scene0005 O2→O0（g17 no_spot 654 s）、stkb3_scene0011 O2→O0（g17 IK 種子超界當掉）。印每步結果、放置區格、耗時。ROS_DOMAIN_ID=59。"""
import json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17d as PC
T = json.loads((REPO / "data/eval/llm_label_tasks_t2_g17/tasks.json").read_text())["tasks"]
SEL = [("stkb3_scene0015", 0, 1), ("stkb3_scene0005", 2, 0), ("stkb3_scene0011", 2, 0)]
proc = PC.OracleProc()
try:
    home = proc.ask(cmd="home")["q"]
    for sc, a, b in SEL:
        t = next(t for t in T if (t["scene"], t["a"], t["b"]) == (sc, a, b))
        sg, s0 = PC.load(REPO / "data/eval/llm_label_sg_perview" / sc / "scene_graph.json", home)
        o = PC.Oracle(proc, sc, len(sg["nodes"])); t0 = time.perf_counter()
        ck = PC.check(t["ref_plan"], sg, s0, (a, b), o)
        print(sc, f"O{a}→O{b}", t["condition"], "feasible", ck["feasible"], ck["feedback"], f"{time.perf_counter()-t0:.1f}s", flush=True)
        for L in o.log:
            print("   ", L["cmd"], "O%s" % L["target"], L.get("dest"), "ok" if L.get("ok", L.get("graspable")) else "FAIL",
                  L.get("slot", ""), [(s["slot"], s["gate"]) for s in L.get("slots_tried", [])], L.get("error", ""), flush=True)
finally:
    proc.close()
