#!/home/cho/.pyenv/versions/llava/bin/python3
"""g17e_smoke.py — g17e（g17c 放置區＋bbox 接觸面積最大＋合爪到指墊接觸）冒煙：stkb3_scene0015 O0→O1、stkb3_scene0005 O2→O0、
stkb3_scene0011 O2→O0、stkb3_scene0007 O2→O0（g17d 第 11 題 TCP 不收斂）。印每步結果、放置區格、耗時；pick 印 g17e 記錄欄。ROS_DOMAIN_ID=59。"""
import json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17e as PC
T = json.loads((REPO / "data/eval/llm_label_tasks_t2_g17/tasks.json").read_text())["tasks"]
SEL = [("stkb3_scene0015", 0, 1), ("stkb3_scene0005", 2, 0), ("stkb3_scene0011", 2, 0), ("stkb3_scene0007", 2, 0)]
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
            ch = L.get("chosen")
            if ch:
                print("       axis", ch["axis"], "θ", ch["theta"], "L_u", round(ch["bbox_len_u"], 4), "s", round(ch["depth"], 4), "dc", round(ch["depth_centroid"], 4),
                      "Δz", ch["delta"], "area", round(ch["area"] * 1e4, 2), "/", round(ch["area_max"] * 1e4, 2), "cm2",
                      "fc_bbox", round(ch["fc_bbox"], 4), "fc", round(ch["close_finger"], 4), "links", ch["contact_links"],
                      "tip−c", round(ch["tip_past_centroid"], 4), flush=True)
            elif L["cmd"] == "grasp":
                print("       summary", L.get("summary"), flush=True)
finally:
    proc.close()
