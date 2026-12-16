#!/usr/bin/python3
"""real_r8_task_inputs.py — R8 題目輸入：5 類任務（SPEC_R8_task_menu_viz.md §2、§3.1）。★ 新檔（2026-12-15）。real_r7_task_inputs.py 不改。
句型逐字同正式題目（task_design_20261115/describe_v2.py:55–85、PHRASE）：
  name      Put the <A> on the <B>.
  support   Put the object {on top of|under} the <X> on the <B>.
  direction Put the object {to the left of|to the right of|in front of|behind} the <X> on the <B>.
  conj      Put the object that is {r1} the <X1> and {r2} the <X2> on the <B>.          （r1、r2 為 4 個方向；X1≠X2）
  neg       Put the only object other than the <X> that is not {r} the <X> on the <B>.  （r 為 4 個方向）
題目場景圖節點＝[r_<B>, r_<錨點>…, r_<A>]；描述型的 A 用占位名 r_target_object（不在 named_nodes，CLIP 不對它）。
  依據（讀碼）：plan_formal_pp_bbox 只用 a、b 的 id 做比對（SN.ids）與 named_nodes（ids_pp、goal_pred）；pp_bbox_build.py:87 gt_map 對所有名稱都有鍵。
三種用法：
  --menu <out.json>          終端選單（類型 1–5 → 名稱／關係），寫出規格 JSON 並印出指令
  --spec <spec.json> --show  只驗證並印出指令
  <run> <場> <spec.json>      寫題目檔（data/eval/real_task/tasks.json）與題目場景圖（llm_label_sg_formal_world、llm_label_sg_gt_v2）"""
import hashlib, json, re, sys
from datetime import datetime
from pathlib import Path

PHRASE = {"ontop_of": "on top of", "under": "under", "left_of": "to the left of", "right_of": "to the right of",
          "in_front_of": "in front of", "behind": "behind"}
SUP = ("ontop_of", "under")
DIRS = ("left_of", "right_of", "in_front_of", "behind")
TYPES = ("name", "support", "direction", "conj", "neg")
NAME_RE = re.compile(r"^[a-z]+(?: [a-z]+)*$")
PLACEHOLDER = "target object"


def check_name(s, what):
    if not NAME_RE.match(s or ""):
        raise ValueError(f"{what} 須為小寫英文名詞（可多字、單一空白）：{s!r}")
    if s == PLACEHOLDER:
        raise ValueError(f"{what} 不可用保留名 {PLACEHOLDER!r}")
    return s


def build(spec):
    """spec → (instruction, names[節點名詞], a, b, desc)。不合法 raise ValueError。"""
    ty = spec.get("type")
    if ty not in TYPES:
        raise ValueError(f"類型 {ty!r} 不在 {TYPES}")
    B = check_name(spec.get("B"), "B")
    if ty == "name":
        A = check_name(spec.get("A"), "A")
        if A == B:
            raise ValueError("A 與 B 不可相同")
        nouns = [B, A]; a, b = 1, 0; desc = dict(text=f"the {A}")
    else:
        if ty == "conj":
            rels, xs = list(spec.get("rel") or []), list(spec.get("X") or [])
            if len(rels) != 2 or len(xs) != 2 or any(r not in DIRS for r in rels):
                raise ValueError(f"conj 需要 2 個方向關係 {DIRS} 與 2 個錨點")
            if xs[0] == xs[1]:
                raise ValueError("conj 兩個錨點不可相同")
        else:
            allowed = SUP if ty == "support" else DIRS
            if spec.get("rel") not in allowed:
                raise ValueError(f"{ty} 的關係須為 {allowed}")
            rels, xs = [spec["rel"]], [spec.get("X")]
        xs = [check_name(x, "錨點 X") for x in xs]
        if B in xs:
            raise ValueError("錨點不可與 B 相同")
        nouns = [B, *xs, PLACEHOLDER]; b = 0; a = len(nouns) - 1
        anc = list(range(1, 1 + len(xs)))
        if ty in ("support", "direction"):
            desc = dict(rel=rels[0], anchor=anc[0], text=f"the object {PHRASE[rels[0]]} the {xs[0]}")
        elif ty == "conj":
            desc = dict(rel=rels, anchor=anc, text=f"the object that is {PHRASE[rels[0]]} the {xs[0]} and {PHRASE[rels[1]]} the {xs[1]}")
        else:
            desc = dict(rel=rels[0], anchor=anc[0], text=f"the only object other than the {xs[0]} that is not {PHRASE[rels[0]]} the {xs[0]}")
    ins = f"Put {desc['text']} on the {B}."
    return ins, nouns, a, b, desc


def ask(prompt, choices=None):
    while True:
        s = input(prompt).strip()
        if choices is None:
            try:
                return check_name(s, "名稱")
            except ValueError as e:
                print(f"  ✗ {e}")
                continue
        if s.isdigit() and 1 <= int(s) <= len(choices):
            return choices[int(s) - 1]
        print(f"  ✗ 請輸入 1–{len(choices)}")


def menu():
    print("任務類型：\n  1 name      Put the A on the B.\n  2 support   Put the object on top of / under the X on the B.\n"
          "  3 direction Put the object left of / right of / in front of / behind the X on the B.\n"
          "  4 conj      Put the object that is <方向1> the X1 and <方向2> the X2 on the B.\n"
          "  5 neg       Put the only object other than the X that is not <方向> the X on the B.")
    while True:
        ty = ask("選類型（1–5）：", TYPES)

        def rel_of(opts, tag=""):
            print("  " + "  ".join(f"{i + 1}={PHRASE[r]}" for i, r in enumerate(opts)))
            return ask(f"  關係{tag}（1–{len(opts)}）：", opts)
        spec = dict(type=ty)
        if ty == "name":
            spec["A"] = ask("  要搬的物體 A：")
        elif ty == "conj":
            spec["rel"], spec["X"] = [], []
            for k in (1, 2):
                spec["rel"].append(rel_of(DIRS, str(k))); spec["X"].append(ask(f"  錨點 X{k}："))
        else:
            spec["rel"] = rel_of(SUP if ty == "support" else DIRS); spec["X"] = ask("  錨點 X：")
        spec["B"] = ask("  放到哪個物體上 B：")
        try:
            ins = build(spec)[0]
        except ValueError as e:
            print(f"  ✗ {e}，重來"); continue
        print(f"\n指令：{ins}")
        if input("對嗎？（y＝對，其他＝重選）：").strip() == "y":
            spec["instruction"] = ins
            return spec


def write(run, sc, spec):
    ins, nouns, a, b, desc = build(spec)
    if spec.get("instruction") not in (None, ins):
        raise ValueError(f"規格內 instruction 與重組不符：{spec['instruction']!r} vs {ins!r}")
    g = sc.split("_")[0]; grp = g.rstrip("0123456789"); ev = run / "data" / "eval"
    views = sorted(p.stem for p in (run / "data/captures_fast" / f"multi_{g}" / sc).glob("view_*.png"))
    if len(views) != 12:
        raise SystemExit(f"視角數 {len(views)}")
    names = ["r_" + x.replace(" ", "_") for x in nouns]; N = len(names)
    if len(set(names)) != N:
        raise ValueError(f"節點名稱重複：{names}")
    now = datetime.now().isoformat(timespec="seconds")
    bm = dict(script="llm_label/real_robot/real_r8_task_inputs.py", built=now, spec="SPEC_R8_task_menu_viz.md §2–3", instruction=ins, task_spec=spec,
              note="實機題目輸入：名稱只來自使用者輸入（B、錨點、name 型的 A；描述型 A＝占位 r_target_object）；無 GT 關係（全 0）、無位姿")
    sg = dict(scene=sc, nodes=[dict(id=i, name=n) for i, n in enumerate(names)], views=views,
              on=[[0] * N for _ in range(N)], front_back=[[0] * N for _ in range(N)], left_right=[[0] * N for _ in range(N)], build_meta=bm)
    for root in ("llm_label_sg_formal_world", "llm_label_sg_gt_v2"):
        p = ev / root / sc / "scene_graph.json"
        if p.exists():
            raise FileExistsError(p)
        p.parent.mkdir(parents=True); p.write_text(json.dumps(sg, indent=1, ensure_ascii=False))
    t = dict(group=grp, scene=sc, a=a, b=b, name_a=names[a], name_b=names[b], id_a=names[a][2:], id_b=names[b][2:], n_obj=N, type=spec["type"],
             desc=desc, instruction=ins, cell=f"{grp}|real|{spec['type']}", rank=0)
    t["key"] = hashlib.sha256(json.dumps([sc, ins, t["a"], t["b"]]).encode()).hexdigest()
    tp = ev / "real_task" / "tasks.json"
    if tp.exists():
        raise FileExistsError(tp)
    tp.parent.mkdir(parents=True); tp.write_text(json.dumps(dict(build_meta=bm, tasks=[t]), indent=1, ensure_ascii=False))
    print("題目", t["key"][:16], spec["type"], ins, "；場景圖節點", names, "；a", a, "b", b, "；視角", len(views))


def main():
    if sys.argv[1] == "--menu":
        out = Path(sys.argv[2])
        if out.exists():
            raise FileExistsError(out)
        spec = menu(); out.write_text(json.dumps(spec, indent=1, ensure_ascii=False)); print("→", out); return
    if sys.argv[1] == "--spec":
        print(build(json.loads(Path(sys.argv[2]).read_text()))[0]); return
    write(Path(sys.argv[1]).resolve(), sys.argv[2], json.loads(Path(sys.argv[3]).read_text()))


if __name__ == "__main__":
    main()
