#!/usr/bin/python3
"""real_r7_task_inputs.py — R7 題目輸入：由一句指令產生（SPEC_R7_one_command.md §16）。★ 新檔（2026-12-15）。real_r6b_task_inputs.py 不改。
＝real_r6b_task_inputs.py，差別：名稱與指令不再寫死，改由 `Put the <A> on the <B>.` 解析（對不上 raise）。
  題目場景圖節點＝[r_<B>, r_<A>]（B＝index 0、A＝index 1；同 r6b 的 a＝1、b＝0 慣例）；id＝名詞空白換底線（"green cube"→green_cube）。
  r6b 另有第三個名稱 r_black_bottle：規劃端只用題目 a、b 兩個名稱（plan_formal_pp_bbox.ids_pp 只取 named_nodes(t)），n_obj 在 plan_formal_pp_bbox／w_plan_pp_real／w_clipnames_bbox_real 皆無引用。
  key 公式不變：sha256([場, 指令, a, b])。
用法：real_r7_task_inputs.py <run> <場> "<指令>"      只解析：real_r7_task_inputs.py --parse "<指令>" """
import hashlib, json, re, sys
from datetime import datetime
from pathlib import Path

PAT = re.compile(r"^Put the ([a-z]+(?: [a-z]+)*) on the ([a-z]+(?: [a-z]+)*)\.$")


def parse(ins):
    m = PAT.match(ins)
    if not m:
        raise SystemExit(f"指令格式不符（須為 `Put the <A> on the <B>.`，小寫英文名詞）：{ins!r}")
    a, b = m.group(1), m.group(2)
    if a == b:
        raise SystemExit(f"A 與 B 相同：{a!r}")
    return a, b


def main():
    if sys.argv[1] == "--parse":
        a, b = parse(sys.argv[2]); print(json.dumps(dict(A=a, B=b, id_a=a.replace(" ", "_"), id_b=b.replace(" ", "_")), ensure_ascii=False)); return
    run, sc, ins = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
    A, B = parse(ins); id_a, id_b = A.replace(" ", "_"), B.replace(" ", "_")
    g = sc.split("_")[0]; grp = g.rstrip("0123456789")
    ev = run / "data" / "eval"
    views = sorted(p.stem for p in (run / "data/captures_fast" / f"multi_{g}" / sc).glob("view_*.png"))
    if len(views) != 12:
        raise SystemExit(f"視角數 {len(views)}")
    names = [f"r_{id_b}", f"r_{id_a}"]; N = len(names)
    now = datetime.now().isoformat(timespec="seconds")
    bm = dict(script="llm_label/real_robot/real_r7_task_inputs.py", built=now, spec="SPEC_R7_one_command.md §16", instruction=ins,
              note="實機題目輸入：名稱只來自指令的 A、B；無 GT 關係（全 0）、無位姿")
    sg = dict(scene=sc, nodes=[dict(id=i, name=n) for i, n in enumerate(names)], views=views,
              on=[[0] * N for _ in range(N)], front_back=[[0] * N for _ in range(N)], left_right=[[0] * N for _ in range(N)], build_meta=bm)
    for root in ("llm_label_sg_formal_world", "llm_label_sg_gt_v2"):
        p = ev / root / sc / "scene_graph.json"
        if p.exists():
            raise FileExistsError(p)
        p.parent.mkdir(parents=True); p.write_text(json.dumps(sg, indent=1, ensure_ascii=False))
    t = dict(group=grp, scene=sc, a=1, b=0, name_a=names[1], name_b=names[0], id_a=id_a, id_b=id_b, n_obj=N, type="name",
             desc=dict(text=f"the {A}"), instruction=ins, cell=f"{grp}|real|N{N}", rank=0)
    t["key"] = hashlib.sha256(json.dumps([sc, ins, t["a"], t["b"]]).encode()).hexdigest()
    tp = ev / "real_task" / "tasks.json"
    if tp.exists():
        raise FileExistsError(tp)
    tp.parent.mkdir(parents=True); tp.write_text(json.dumps(dict(build_meta=bm, tasks=[t]), indent=1, ensure_ascii=False))
    print("題目", t["key"][:16], ins, "；場景圖節點", names, "；視角", len(views))


if __name__ == "__main__":
    main()
