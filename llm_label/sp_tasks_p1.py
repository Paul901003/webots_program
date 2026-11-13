#!/home/cho/.pyenv/versions/llava/bin/python3
"""sp_tasks_p1.py — SayPlan 式 P1（單一目標，對應 SayPlan Simple Planning）題目（使用者 2026-11-11 確認規格）。
題目母體：T2 分層 190 題（data/eval/llm_label_tasks_t2_stkb_strat_k10/tasks.json 中 feasible 者；A、B、場景、參考解可行性不變）。
指令：「Put <A 的描述> on the <B 的名稱>.」；不給 ID、無目標狀態句（SayPlan 附錄 C／J）。B 一律用名稱。
A 的描述 5 類（對應 SayPlan 附錄 C 標註的推理類型），每類各成一題（同一題目可出現在多類）：
  name      : the <A>                                                          （based on node name）
  support   : the object on top of / under the <X>                             （parent / children）
  direction : the object to the left of / to the right of / in front of / behind the <X>   （sibling）
  conj      : the object that is <r1> the <X1> and <r2> the <X2>；兩個條件各自單獨都不唯一（conjunctive query）
  neg       : the only object other than the <X> that is not <r> the <X>       （negation predicate）
條件：描述在場景圖上恰好指到 A；錨點 X ∉ {A, B}；A（name 類）、B、錨點的名稱在該場景唯一（重名者如 cups1/cups2 不可用名稱指代）。
  多種描述可用時取固定順序第一個：關係依上列順序、錨點依 O 編號、conj 依 (關係, 錨點) 組合的字典序。
關係來源：plan_llava_g17.sg_json（與 prompt 場景圖同一函式）。
驗證（獨立路徑）：用原始 scene_graph.json 的 on 矩陣＋G17.dir_states 重新解析每條描述（結構化欄位，不讀指令文字），斷言恰好 = {A}；
  指令不含 O<數字>；指令中的名稱都在該場景名稱集合；各類題數 = 規格表（name 177、support 88、direction 39、conj 15、neg 93）。
輸出：data/eval/llm_label_tasks_sp_p1/tasks.json（已存在則 raise）。
"""
import datetime
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava as PL                       # noqa: E402
import plan_llava_g17 as G17                  # noqa: E402
import sp_names as SN                         # noqa: E402

SRC = REPO / "data" / "eval" / "llm_label_tasks_t2_stkb_strat_k10" / "tasks.json"
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"
OUT = REPO / "data" / "eval" / "llm_label_tasks_sp_p1" / "tasks.json"
SUP = ("ontop_of", "under")
DIRS = ("left_of", "right_of", "in_front_of", "behind")
PHRASE = {"ontop_of": "on top of", "under": "under", "left_of": "to the left of", "right_of": "to the right of",
          "in_front_of": "in front of", "behind": "behind"}
EXPECT = dict(name=(40, 45, 46, 46), support=(16, 26, 19, 27), direction=(14, 8, 13, 4), conj=(0, 4, 7, 4), neg=(16, 31, 20, 26))


def states(sg):
    d = json.loads(G17.sg_json(sg))
    return {int(n["id"][1:]): set(n["state"]) for n in d["nodes"]}


def describe(sg, a, b):
    S, N = states(sg), len(sg["nodes"])
    nm = [PL.gt_noun(n["name"]) for n in sg["nodes"]]
    cnt = Counter(nm)
    uniq_name = {k for k in range(N) if cnt[nm[k]] == 1}
    anchors = [x for x in range(N) if x not in (a, b) and x in uniq_name]
    has = lambda i, r, x: f"{r}(O{x})" in S[i]
    out = {}
    if a in uniq_name:
        out["name"] = dict(text=f"the {nm[a]}")
    for r, x in ((r, x) for r in SUP for x in anchors):
        if [i for i in range(N) if i != x and has(i, r, x)] == [a]:
            out["support"] = dict(rel=r, anchor=x, text=f"the object {PHRASE[r]} the {nm[x]}"); break
    for r, x in ((r, x) for r in DIRS for x in anchors):
        if [i for i in range(N) if i != x and has(i, r, x)] == [a]:
            out["direction"] = dict(rel=r, anchor=x, text=f"the object {PHRASE[r]} the {nm[x]}"); break
    rels = [(r, x) for r in DIRS for x in anchors if has(a, r, x)]
    for (r1, x1), (r2, x2) in itertools.combinations(rels, 2):
        if x1 == x2:
            continue
        w1 = [i for i in range(N) if has(i, r1, x1)]; w2 = [i for i in range(N) if has(i, r2, x2)]
        if len(w1) > 1 and len(w2) > 1 and [i for i in w1 if i in w2] == [a]:
            out["conj"] = dict(rel=[r1, r2], anchor=[x1, x2],
                               text=f"the object that is {PHRASE[r1]} the {nm[x1]} and {PHRASE[r2]} the {nm[x2]}"); break
    for r, x in ((r, x) for r in DIRS for x in anchors):
        if [i for i in range(N) if i != x and not has(i, r, x)] == [a]:
            out["neg"] = dict(rel=r, anchor=x, text=f"the only object other than the {nm[x]} that is not {PHRASE[r]} the {nm[x]}"); break
    return out, (b in uniq_name), nm


def resolve(sg, typ, d, a):
    """獨立解析：用原始 on 矩陣與 dir_states（不經 sg_json 文字），回傳符合描述的節點集合。"""
    N = len(sg["nodes"]); on = sg["on"]
    dirs = {i: set(G17.dir_states(sg, i)) for i in range(N)}

    def rel(i, r, x):
        if r == "ontop_of":
            return bool(on[i][x])
        if r == "under":
            return bool(on[x][i])
        return f"{r}(O{x})" in dirs[i]
    if typ == "name":
        return {i for i in range(N) if PL.gt_noun(sg["nodes"][i]["name"]) == PL.gt_noun(sg["nodes"][a]["name"])}
    if typ in ("support", "direction"):
        return {i for i in range(N) if i != d["anchor"] and rel(i, d["rel"], d["anchor"])}
    if typ == "conj":
        return {i for i in range(N) if all(rel(i, r, x) for r, x in zip(d["rel"], d["anchor"]))}
    if typ == "neg":
        return {i for i in range(N) if i != d["anchor"] and not rel(i, d["rel"], d["anchor"])}
    raise ValueError(typ)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    T = json.loads(SRC.read_text())
    feas = [t for t in T["records"] if t["feasible"]]
    if len(feas) != 190:
        raise RuntimeError(f"可行題 {len(feas)} != 190")
    recs, cnt = [], Counter()
    for t in feas:
        sg = json.loads((SG_ROOT / t["scene"] / "scene_graph.json").read_text())
        if sg["build_meta"]["script"] != "llm_label/build_sg_stkb_world.py":
            raise RuntimeError(f"{t['scene']} 場景圖來源不符")
        idl = SN.ids(sg)
        desc, b_ok, nm = describe(sg, t["a"], t["b"])
        if not b_ok:
            raise RuntimeError(f"{t['scene']} B 名稱不唯一（規格假設 B 一律可用名稱）")
        for typ in ("name", "support", "direction", "conj", "neg"):
            if typ not in desc:
                continue
            d = desc[typ]
            if resolve(sg, typ, d, t["a"]) != {t["a"]}:
                raise RuntimeError(f"{t['scene']} {typ} 描述未唯一指到 A：{d}")
            instr = f"Put {d['text']} on the {nm[t['b']]}."
            if re.search(r"\bO\d+\b", instr):
                raise RuntimeError(f"指令含 ID：{instr}")
            for u in [nm[t["a"]]] * (typ == "name") + [nm[t["b"]]] + [nm[x] for x in ([d["anchor"]] if isinstance(d.get("anchor"), int) else d.get("anchor", []))]:
                if f"the {u}" not in instr or nm.count(u) != 1:
                    raise RuntimeError(f"指令名稱 {u!r} 不在指令或不唯一：{instr}")
            cnt[(typ, t["n_obj"])] += 1
            recs.append(dict(scene=t["scene"], a=t["a"], b=t["b"], id_a=idl[t["a"]], id_b=idl[t["b"]], n_obj=t["n_obj"],
                             condition=t["condition"], t2_cell=t["cell"], t2_rank=t["rank"], type=typ, desc=d, instruction=instr,
                             ref_plan=t["ref_plan"], ref_check=t["ref_check"]))
    for typ, exp in EXPECT.items():
        got = tuple(cnt[(typ, n)] for n in (3, 4, 5, 6))
        if got != exp:
            raise RuntimeError(f"{typ} 題數 {got} != 規格 {exp}")
    OUT.parent.mkdir(parents=True)
    OUT.write_text(json.dumps(dict(build_meta=dict(
        script="llm_label/sp_tasks_p1.py", built=datetime.datetime.now().isoformat(timespec="seconds"), source=str(SRC.relative_to(REPO)),
        source_meta=T["build_meta"], scene_graph_root=str(SG_ROOT.relative_to(REPO)), counts={f"{k}|N{n}": v for (k, n), v in sorted(cnt.items())},
        n_tasks=len(recs), rule=__doc__), records=recs), indent=1, ensure_ascii=False))
    print("寫入", OUT, len(recs), dict(Counter(r["type"] for r in recs)))


if __name__ == "__main__":
    main()
