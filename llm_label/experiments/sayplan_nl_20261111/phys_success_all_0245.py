#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""phys_success_all_0245.py — 用 plan_exec_phys_report.py 的成功規則（completed ∧ A–B 接觸 ∧ A 中心高於 B）判 phys_repro_0245／phys_slip_0245／phys_hold_0245 每一次（2026-11-15）。"""
import json, sys, glob
from pathlib import Path
H = Path("/home/cho/webots_program_arm/llm_label/experiments/sayplan_nl_20261111"); sys.path.insert(0, str(H))
import plan_exec_phys_report as PR
fs = sorted(glob.glob(str(H/"phys_repro_0245/C*.json"))) + sorted(glob.glob(str(H/"phys_slip_0245/*sync.json"))) + sorted(glob.glob(str(H/"phys_hold_0245/*_[01].json")))
fs = [f for f in fs if not f.endswith(("_trace.json","_rec.json","compare.json"))]
for f in fs:
    d = json.loads(Path(f).read_text())
    for k, r in enumerate(d["rows"]):
        la = r["contacts_last"].get(r["A"])
        pa = {tuple(round(v, 6) for v in p) for p in la["snap"][r["A"]]} if la else set()
        pb = {tuple(round(v, 6) for v in p) for p in la["snap"].get(r["B"], [])} if la else set()
        g = PR.geom(r["final"]); ab = len(pa & pb); above = g[r["A"]]["cenz"] > g[r["B"]]["cenz"]
        print(f"{Path(f).parent.name}/{Path(f).stem}#{k}".ljust(28), "completed", str(r["completed"]).ljust(5), "A-B接觸", ab, "A在B上", above, "→ 成功", r["completed"] and ab > 0 and above,
              " 叉子最終z %.4f" % r["final"][r["A"]]["pos"][2], "B", r["B"])
