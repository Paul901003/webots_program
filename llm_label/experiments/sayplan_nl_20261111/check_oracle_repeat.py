#!/home/cho/.pyenv/versions/llava/bin/python3
"""check_oracle_repeat.py — check_oracle_fast 中逐步結果不同的 4 筆（#27、#76、#191、#314），舊版與加速版 oracle 各重跑 2 次，
判斷差異來自加速（IK）還是 oracle 本身重跑就會不同（使用者 2026-11-11「開始」規格 B 驗證 4 的後續）。只讀、不寫任何資料檔。
流程同 check_oracle_fast.py（plan_check_g17h_lazy.check、HOME 起始、每題新 Oracle 快取、steps_log）。需 move_group（ROS_DOMAIN_ID=59）。
"""
import json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17h_lazy as PC          # noqa: E402
import t2_feasible_g17h_lazy as FL         # noqa: E402
T = json.loads((REPO / "data/eval/llm_label_tasks_t2_stkb_strat_k10/tasks.json").read_text())["records"]
SK = ("cmd", "target", "graspable", "ok", "gate", "axis", "theta", "h_sign", "sign", "slot")
IDX = [26, 75, 190, 313]
for name, path in (("舊版", "llm_label/exec/grasp_oracle_g17h_lazy_mm2_sgw.py"), ("加速版", "llm_label/exec/grasp_oracle_g17h_lazy_mm2_sgw_fast.py")):
    for rep in (1, 2):
        proc = PC.OracleProc(REPO / path)
        try:
            home = proc.ask(cmd="home")["q"]
            for i in IDX:
                t = T[i]; sg, s0 = PC.load(REPO / "data/eval/llm_label_sg_stkb_world" / t["scene"] / "scene_graph.json", home)
                o = PC.Oracle(proc, t["scene"], len(sg["nodes"]))
                ck = PC.check(t["ref_plan"], sg, s0, (t["a"], t["b"]), o)
                st = [{k: s.get(k) for k in SK} for s in FL.steps_log(o.log)]
                rec = [{k: s.get(k) for k in SK} for s in t["oracle_steps"]]
                print(f"{name} 第{rep}次 #{i + 1} {t['scene']} 可行={ck['feasible']} 與篩題紀錄逐步相同={st == rec} | "
                      + " ; ".join(f"{s['cmd']} O{s['target']} {s.get('axis')},{s.get('theta')},{s.get('h_sign')},{s.get('sign')},{s.get('slot')},{s.get('graspable', s.get('ok'))}" for s in st), flush=True)
        finally:
            proc.close()
