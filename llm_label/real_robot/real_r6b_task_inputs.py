#!/usr/bin/python3
"""real_r6b_task_inputs.py — R6b 第 b1／b2 步的「題目輸入」（SPEC_R6_real_perception.md §7）。★ 新檔（2026-12-14）。
實機沒有 GT；題目輸入只有使用者告知的物體名稱（12-14：「白色方塊綠色方塊跟黑色瓶子」）與一句指令。
寫進 <run>/data/eval/（已存在 raise）：
  llm_label_sg_formal_world/<場>/scene_graph.json、llm_label_sg_gt_v2/<場>/scene_graph.json：同一份「只有名稱」的題目場景圖
    nodes＝[r_white_cube, r_green_cube, r_black_bottle]（gt_noun 去掉 r_ 前綴→ white cube…）、views＝拍到的 12 視角名；
    on／front_back／left_right 全 0（題目不給關係；P-P 規劃只用預測場景圖的關係，這份只取名稱 id，見 plan_formal_pp_bbox.py:217）。
  real_task/tasks.json：1 題 name 型（a＝綠、b＝白），指令 "Put the green cube on the white cube."（SPEC §7.4）。
用法：real_r6b_task_inputs.py <run> <場>"""
import hashlib, json, sys
from datetime import datetime
from pathlib import Path

run, sc = Path(sys.argv[1]).resolve(), sys.argv[2]
g = sc.split("_")[0]; grp = g.rstrip("0123456789")
ev = run / "data" / "eval"
views = sorted(p.stem for p in (run / "data/captures_fast" / f"multi_{g}" / sc).glob("view_*.png"))
if len(views) != 12:
    raise SystemExit(f"視角數 {len(views)}")
names = ["r_white_cube", "r_green_cube", "r_black_bottle"]; N = len(names)
now = datetime.now().isoformat(timespec="seconds")
bm = dict(script="llm_label/real_robot/real_r6b_task_inputs.py", built=now, spec="SPEC_R6_real_perception.md §7",
          note="實機題目輸入：只有使用者告知的物體名稱；無 GT 關係（全 0）、無位姿")
sg = dict(scene=sc, nodes=[dict(id=i, name=n) for i, n in enumerate(names)], views=views,
          on=[[0] * N for _ in range(N)], front_back=[[0] * N for _ in range(N)], left_right=[[0] * N for _ in range(N)], build_meta=bm)
for root in ("llm_label_sg_formal_world", "llm_label_sg_gt_v2"):
    p = ev / root / sc / "scene_graph.json"
    if p.exists():
        raise FileExistsError(p)
    p.parent.mkdir(parents=True); p.write_text(json.dumps(sg, indent=1, ensure_ascii=False))
ins = "Put the green cube on the white cube."
t = dict(group=grp, scene=sc, a=1, b=0, name_a=names[1], name_b=names[0], id_a="green_cube", id_b="white_cube", n_obj=N, type="name",
         desc=dict(text="the green cube"), instruction=ins, cell=f"{grp}|real|N{N}", rank=0)
t["key"] = hashlib.sha256(json.dumps([sc, ins, t["a"], t["b"]]).encode()).hexdigest()
tp = ev / "real_task" / "tasks.json"
if tp.exists():
    raise FileExistsError(tp)
tp.parent.mkdir(parents=True); tp.write_text(json.dumps(dict(build_meta=bm, tasks=[t]), indent=1, ensure_ascii=False))
print("題目", t["key"][:16], ins, "；場景圖節點", names, "；視角", len(views))
