#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""phys_llm_v5c_report.py — ＝phys_formal_report.py 複本，唯一差別：P-P 列（mode＝pp）的 lifts 取 steps 的 lifted_obj／lift_dz（動作字串是預測節點，不換 GT）；G-G 列與成功判定一字不改。★ 新檔。
原說明：phys_formal_report.py — phys_formal_sync.py 結果的成功判定（使用者 2026-11-19「好」）。★ 新檔；plan_exec_phys_report.py 不動。
判定與 sayplan_nl_20261111/plan_exec_phys_report.py 一字不差（直接 import 其 geom／on_set）：
  成功＝completed ∧ A–B 接觸點座標重合（取到 1 µm，contacts_last[A] 快照）∧ 最終 cenz(A) > cenz(B)。
  一致性檢查（raise）：init 位姿（生成＋靜置 1.5 s）算出的 on 集合 ＝ 場景圖 on 矩陣。
差別只有：場景圖依組讀（nb/occb → llm_label_sg_formal_world、stkb → llm_label_sg_stkb_world）；列以 key 識別；moved_settle 為 None。
用法：phys_formal_report.py <phys_formal_runs/ 下的 json>；寫 <輸入名>_report.json；印每題一行與合計。
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label" / "experiments" / "sayplan_nl_20261111"))
import plan_exec_phys_report as PR   # noqa: E402

SG_ROOT = {"nb": "llm_label_sg_formal_world", "occb": "llm_label_sg_formal_world", "stkb": "llm_label_sg_stkb_world"}


def main():
    src = Path(sys.argv[1]); d = json.loads(src.read_text()); out = []
    for r in d["rows"]:
        sg = json.loads((REPO / "data" / "eval" / SG_ROOT[r["group"]] / r["scene"] / "scene_graph.json").read_text())
        names = [x["name"] for x in sg["nodes"]]
        on_sg = {(names[i], names[j]) for i in range(len(names)) for j in range(len(names)) if sg["on"][i][j]}
        on_init = PR.on_set(r["init"])
        if on_init != on_sg:
            raise RuntimeError(f"{r['scene']} {r['key'][:16]}：init on {sorted(on_init)} ≠ 場景圖 on {sorted(on_sg)}")
        on_final = PR.on_set(r["final"])
        lifts = []
        for st in r["steps"]:
            if r.get("mode") == "pp":
                if "lifted_obj" in st:
                    lifts.append(dict(obj=st["lifted_obj"], lift_dz_cm=round(st["lift_dz"] * 100, 2)))
                continue
            if st["action"].startswith("pick"):
                x = names[int(st["action"].split("(O")[1].split(")")[0])]
                lifts.append(dict(obj=x, lift_dz_cm=round((st["poses"][x]["pos"][2] - r["init"][x]["pos"][2]) * 100, 2)))
        others = {n: float(np.linalg.norm(np.array(r["final"][n]["pos"]) - np.array(r["init"][n]["pos"]))) * 100
                  for n in names if n not in r["picked"]}
        om = max(others, key=others.get) if others else None
        cl = r.get("contacts_last")
        if cl is None:
            raise RuntimeError(f"{r['scene']}：無 contacts_last")
        la = cl.get(r["A"])
        pa = {tuple(round(v, 6) for v in p) for p in la["snap"][r["A"]]} if la else set()
        pb = {tuple(round(v, 6) for v in p) for p in la["snap"].get(r["B"], [])} if la else set()
        contact_ab = len(pa & pb); g_f = PR.geom(r["final"]); above = g_f[r["A"]]["cenz"] > g_f[r["B"]]["cenz"]
        ok = r["completed"] and contact_ab > 0 and above
        out.append(dict(key=r["key"], scene=r["scene"], group=r["group"], cell=r["cell"], rank=r["rank"], type=r["type"], n_steps=r["n_steps"],
                        plan=r["plan"], A=r["A"], B=r["B"], completed=r["completed"], stop=r["stop"], contact_ab=contact_ab, a_above_b=bool(above),
                        a_last_contact_t=None if la is None else la["t"], t_end_sim=r.get("t_end_sim"), goal_on_gtrule=(r["A"], r["B"]) in on_final,
                        success=ok, grips=[s["grip"] for s in r["steps"] if s["grip"]], lifts=lifts,
                        others_max_cm=None if om is None else round(others[om], 2), others_max_obj=om, on_final=sorted(on_final), on_init=sorted(on_init)))
    (src.with_name(src.stem + "_report.json")).write_text(json.dumps(dict(build_meta=dict(
        script="llm_label/experiments/task_design_20261115/phys_llm_v5c_report.py", source=src.name, base="plan_exec_phys_report.py",
        success_rule="completed ∧ A–B 接觸點座標重合(1µm) ∧ cenz(A)>cenz(B)", PEN=PR.GR.PEN, GAP=PR.GR.GAP, ON_XY=PR.GR.ON_XY), rows=out),
        indent=1, ensure_ascii=False))
    for x in out:
        print(f"{x['cell']}#{x['rank']} {x['scene']} {x['A']}→{x['B']} 完成={x['completed']}({x['stop']}) 夾取={x['grips']} 抬升={PR.lift_s(x)} "
              f"接觸點={x['contact_ab']} A在B上={x['a_above_b']} 成功={x['success']} 其他最大位移={x['others_max_cm']}({x['others_max_obj']})")
    print(f"成功 {sum(x['success'] for x in out)}/{len(out)}")


if __name__ == "__main__":
    main()
