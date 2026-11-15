#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_exec_phys_report.py — plan_exec_phys.py 結果判定與彙整（2026-11-13 使用者「好」）。
成功（2026-11-13 使用者選 A「接觸」）＝執行完全部步驟（completed）且 A 與 B 接觸且 A 在 B 上方：
  接觸：contacts_last[A]（A 最後一次接觸點非空那一步的整場快照）中，A 的接觸點與同一步 B 的接觸點至少一點座標相同（取到 1 µm；
    實測 stkb3_scene0002 cups 與 pudding_box 的接觸點 8/8 重合、距離 0.000 mm；Webots node_id 只標查詢物體自己，故以座標配對）。
  上方：最終位姿下 cenz(A) > cenz(B)（同 compute_on 第 3 條）。
參考欄位（不作成功判定）：goal_on_gtrule＝最終位姿套 GT on 規則（下述），與先前版本比較用。
GT on 規則：srp/stage3_graph/gt_relations.compute_on（PEN 0.015 m、GAP 0.03 m、ON_XY 0.30；專案 GT 定義，不另訂）；
  幾何同 gt_relations.obj_geom：V＝(GT 網格頂點 − ycb_center) @ Rᵀ ＋ pos，只把位姿來源換成 Webots 讀回的 Solid pos、rot（3×3）。
一致性檢查（raise）：每題用 init 位姿（生成＋靜置 1.5 s 後）算出的 on 集合 ＝ 場景圖 llm_label_sg_stkb_world/<scene>/scene_graph.json 的 on 矩陣
  （該矩陣即 relations.json＝compute_on(annotations 位姿)）；不等表示靜置後支撐關係已變，判定基準不一致。
另列（只記事實，不推原因）：
  每次 pick 後被夾物 z 相對 init 的變化（lift_dz_cm）；
  未被夾的物體最終位置相對 init 的最大位移（others_max_cm）與是哪一個。
用法：plan_exec_phys_report.py <plan_exec_phys 輸出 json>；stdout 表；寫 <輸入名>_report.json。
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "srp" / "stage3_graph"))
import gt_relations as GR  # noqa: E402

EM = GR.EM
MESH = {}


def geom(poses):
    out = {}
    for n, p in poses.items():
        if n not in MESH:
            MESH[n] = EM.load_mesh(n)
        R = np.array(p["rot"], float).reshape(3, 3)
        V = (MESH[n].vertices - EM.ycb_center(n)) @ R.T + np.asarray(p["pos"], float)
        out[n] = {"xmin": V[:, 0].min(), "xmax": V[:, 0].max(), "ymin": V[:, 1].min(), "ymax": V[:, 1].max(),
                  "top": V[:, 2].max(), "bot": V[:, 2].min(), "cenz": float(V[:, 2].mean()),
                  "area": (V[:, 0].max() - V[:, 0].min()) * (V[:, 1].max() - V[:, 1].min())}
    return out


def on_set(poses):
    return {(r["x"], r["y"]) for r in GR.compute_on(geom(poses))}


def lift_s(x):
    return ", ".join("%s %+.2f" % (l["obj"], l["lift_dz_cm"]) for l in x["lifts"])


def main():
    src = Path(sys.argv[1]); d = json.loads(src.read_text()); out = []
    for r in d["rows"]:
        sg = json.loads((REPO / "data" / "eval" / "llm_label_sg_stkb_world" / r["scene"] / "scene_graph.json").read_text())
        names = [x["name"] for x in sg["nodes"]]
        on_sg = {(names[i], names[j]) for i in range(len(names)) for j in range(len(names)) if sg["on"][i][j]}
        on_init = on_set(r["init"])
        if on_init != on_sg:
            raise RuntimeError(f"{r['scene']}#{r['task_index']}：init on {sorted(on_init)} ≠ 場景圖 on {sorted(on_sg)}")
        on_final = on_set(r["final"])
        lifts = []
        for st in r["steps"]:
            if st["action"].startswith("pick"):
                x = names[int(st["action"].split("(O")[1].split(")")[0])]
                lifts.append(dict(obj=x, lift_dz_cm=round((st["poses"][x]["pos"][2] - r["init"][x]["pos"][2]) * 100, 2)))
        others = {n: float(np.linalg.norm(np.array(r["final"][n]["pos"]) - np.array(r["init"][n]["pos"]))) * 100
                  for n in names if n not in r["picked"]}
        om = max(others, key=others.get) if others else None
        cl = r.get("contacts_last")
        if cl is None:
            raise RuntimeError(f"{r['scene']}#{r['task_index']}：無 contacts_last（需 2026-11-13 接觸追蹤版 plan_exec_phys.py）")
        la = cl.get(r["A"])
        pa = {tuple(round(v, 6) for v in p) for p in la["snap"][r["A"]]} if la else set()
        pb = {tuple(round(v, 6) for v in p) for p in la["snap"].get(r["B"], [])} if la else set()
        contact_ab = len(pa & pb); g_f = geom(r["final"]); above = g_f[r["A"]]["cenz"] > g_f[r["B"]]["cenz"]
        ok = r["completed"] and contact_ab > 0 and above
        out.append(dict(scene=r["scene"], task_index=r["task_index"], n_steps=r["n_steps"], plan=r["plan"], A=r["A"], B=r["B"],
                        completed=r["completed"], stop=r["stop"], contact_ab=contact_ab, a_above_b=bool(above),
                        a_last_contact_t=None if la is None else la["t"], t_end_sim=r.get("t_end_sim"),
                        goal_on_gtrule=(r["A"], r["B"]) in on_final, success=ok,
                        grips=[s["grip"] for s in r["steps"] if s["grip"]], lifts=lifts,
                        others_max_cm=None if om is None else round(others[om], 2), others_max_obj=om,
                        on_final=sorted(on_final), on_init=sorted(on_init), moved_settle=r["moved_settle"]))
    (src.with_name(src.stem + "_report.json")).write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, source=src.name,
        success_rule="completed ∧ A–B 接觸點座標重合(1µm) ∧ cenz(A)>cenz(B)", on_rule_ref="srp/stage3_graph/gt_relations.compute_on", PEN=GR.PEN, GAP=GR.GAP, ON_XY=GR.ON_XY), rows=out), indent=1, ensure_ascii=False))
    print("| 場景#題 | 步數 | 計畫 | A → B | 執行完 | 夾取判定 | 每次 pick 後被夾物抬升 cm | A–B 接觸點數 | A 在 B 上方 | 成功 | GT 規則 on（參考） | 未夾物最大位移 cm（物體） | 靜置有移動（A/B/其他被夾/旁觀） |")
    for x in out:
        m = x["moved_settle"]
        print(f"| {x['scene']}#{x['task_index']} | {x['n_steps']} | {' '.join(x['plan'])} | {x['A']} → {x['B']} | {'是' if x['completed'] else '否（' + str(x['stop']) + '）'} | "
              f"{', '.join(x['grips'])} | {lift_s(x)} | {x['contact_ab']} | {'是' if x['a_above_b'] else '否'} | {'是' if x['success'] else '否'} | {'是' if x['goal_on_gtrule'] else '否'} | "
              f"{x['others_max_cm']}（{x['others_max_obj']}） | {'/'.join('是' if m[k] else '否' for k in ('A', 'B', 'other_picked', 'bystander'))} |")
    print(f"成功 {sum(x['success'] for x in out)}/{len(out)}")


if __name__ == "__main__":
    main()
