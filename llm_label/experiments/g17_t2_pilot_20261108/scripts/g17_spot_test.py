"""修正後空位：stkb3_scene0006 參考解 pick(O1) place(O1,table)，以及 stkb3_scene0004 pick(O1) place(O1,table)（原本第一名就通過）。只印出。"""
import sys, json, time, numpy as np
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label")
import plan_check_g17 as PC
from pathlib import Path
SG = Path("/home/cho/webots_program_arm/data/eval/llm_label_sg_perview")
proc = PC.OracleProc()
try:
    home = proc.ask(cmd="home")["q"]
    for sc in ("stkb3_scene0006", "stkb3_scene0004"):
        sg, s0 = PC.load(SG / sc / "scene_graph.json", home)
        orc = PC.Oracle(proc, sc, len(sg["nodes"])); t = time.time()
        r = PC.check([{"action": "pick", "target": "O1"}, {"action": "place", "target": "O1", "destination": "table"}, {"action": "done"}], sg, s0, (1, 0), orc)
        lg = [l for l in orc.log if l["cmd"] == "place"][0]
        c = np.array(sg["nodes"][1]["centroid_m"]) + np.array(lg.get("dd", [np.nan] * 3))
        print(sc, f"{time.time()-t:.1f}s", "feedback", r["feedback"], "| place ok", lg["ok"], "空位名次", lg.get("spot_rank"), "/", lg.get("n_spots"),
              "dd", np.round(lg.get("dd", []), 3).tolist(), "放下後距底座", round(float(np.hypot(c[0] + 0.4, c[1])), 3),
              "前幾名", [(s["rank"], s["gate"], round(float(np.hypot(sg["nodes"][1]["centroid_m"][0] + s["dd"][0] + 0.4, sg["nodes"][1]["centroid_m"][1] + s["dd"][1])), 3)) for s in lg.get("spots_tried", [])][:8])
finally:
    proc.close()
