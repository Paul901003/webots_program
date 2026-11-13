#!/home/cho/.pyenv/versions/llava/bin/python3
"""g17b_smoke.py — g17b（place table→場外）＋IK 種子修正 的冒煙測試：篩題 i=6（stkb3_scene0005 O2→O0，舊版 no_spot 654 s）
與 i=14（stkb3_scene0011 O2→O0，舊版 IK 種子超界當掉）。印每步回饋、耗時、table 步的 new_moved。ROS_DOMAIN_ID=59。"""
import json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17b as PC
T = json.loads((REPO / "data/eval/llm_label_tasks_t2_g17/tasks.json").read_text())["tasks"]
proc = PC.OracleProc()
try:
    home = proc.ask(cmd="home")["q"]
    for i in (6, 14):
        t = T[i]; sg, s0 = PC.load(REPO / "data/eval/llm_label_sg_perview" / t["scene"] / "scene_graph.json", home)
        o = PC.Oracle(proc, t["scene"], len(sg["nodes"])); t0 = time.perf_counter()
        ck = PC.check(t["ref_plan"], sg, s0, (t["a"], t["b"]), o)
        print(i, t["scene"], f"O{t['a']}→O{t['b']}", t["condition"], "feasible", ck["feasible"], ck["fail_kind"], ck["feedback"], f"{time.perf_counter()-t0:.1f}s")
        for L in o.log:
            print("   ", L["cmd"], "O%s" % L["target"], L.get("dest"), "ok" if L.get("ok", L.get("graspable")) else "FAIL",
                  "teleport new_moved=%s" % [round(v, 3) for v in L["new_moved"]] if L.get("teleport") else "", L.get("error", ""))
finally:
    proc.close()
