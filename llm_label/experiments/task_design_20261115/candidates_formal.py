#!/home/cho/.pyenv/versions/llava/bin/python3
"""candidates_formal.py — 正式出題「Put A on B」候選母體與固定順序（TASK_SPEC.md §4、§5、§8、§13 步驟 2，使用者 2026-11-16 確認）。
場景：formal_pool.scene_pool（nb 515、occb 1157、stkb 821）。場景圖：nb/occb ← data/eval/llm_label_sg_formal_world（build_sg_formal.py），
  stkb ← data/eval/llm_label_sg_stkb_world（build_sg_stkb_world.py）。兩者計算相同（build_sg_formal 直接 import run_scene）。
組合規則同 llm_label/t2_candidates_strat.py（A≠B、on[A][B]=0；條件定義、參考解 t2_tasks_g17.ref_plan 直接 import），差別：
  (a) B 的種類 ∈ formal_pool.B_TYPES（13 種）；參考解裡所有 pick 的物體（A、要先拿開的、A_under_B 時壓在 A 上的 B）∈ 可搬 38 種。
  (b) 指令：「Put <A 的描述> on the <B 的名稱>.」；A 的描述類別＝sp_tasks_p1.describe 列出的適用類別（name/support/direction/conj/neg），
      用 int(sha256(f"{SEED}|desc|{scene}|{a}|{b}"), 16) % len(適用) 抽 1 類（適用類別依固定順序排）。
  不出（計數，報在 build_meta.dropped）：pick 物體不在可搬；B 名稱在場景不唯一；A 一類描述都不適用（使用者 2026-11-16 確認）。
  依序判斷，每題只記第一個不符的原因。
驗證：抽到的描述用 sp_tasks_p1.resolve（獨立路徑，讀 on 矩陣＋dir_states）反解，恰好 = {A}；指令不含 O<數字>；指令中名稱在場景唯一。
格子＝組 × 條件 × N；格內依 sha256(f"{SEED}|{scene}|{a}|{b}") 由小到大（同 t2_candidates_strat）。
輸出：data/eval/llm_label_tasks_formal_cand/candidates.json（已存在則 raise）。
"""
import datetime
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label"))
sys.path.insert(0, str(HERE))
import formal_pool as F                       # noqa: E402
import sp_names as SN                         # noqa: E402
import sp_tasks_p1 as P1                      # noqa: E402
import t2_tasks_g17 as T2                     # noqa: E402

SEED = 42
SG_ROOT = {"nb": "llm_label_sg_formal_world", "occb": "llm_label_sg_formal_world", "stkb": "llm_label_sg_stkb_world"}
SG_SCRIPT = {"llm_label_sg_formal_world": "llm_label/experiments/task_design_20261115/build_sg_formal.py",
             "llm_label_sg_stkb_world": None}
OUT = REPO / "data" / "eval" / "llm_label_tasks_formal_cand" / "candidates.json"
CONDS = ("both_clear", "A_covered", "B_covered", "A_under_B", "both_covered")
TYPES = ("name", "support", "direction", "conj", "neg")
GROUPS = ("nb", "occb", "stkb")


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def load_sg(g, sc):
    p = REPO / "data" / "eval" / SG_ROOT[g] / sc / "scene_graph.json"
    raw = p.read_bytes()
    sg = json.loads(raw)
    bm = sg["build_meta"]
    if sg["scene"] != sc or bm["script"] != "llm_label/build_sg_stkb_world.py" or bm.get("wrapper") != SG_SCRIPT[SG_ROOT[g]]:
        raise RuntimeError(f"{sc}: 場景圖來源不符 {bm.get('script')} {bm.get('wrapper')}")
    return sg, hashlib.sha256(raw).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    F.check_b_types()
    movable, btypes = set(F.MOVABLE), set(F.B_TYPES)
    cells, dropped, sg_sha, n_scenes, type_cnt = {}, Counter(), {}, {}, Counter()
    for g in GROUPS:
        pool = F.scene_pool(g)
        n_scenes[g] = {n: len(v) for n, v in pool.items()}
        for N, scs in pool.items():
            for s in scs:
                sg, sg_sha[s] = load_sg(g, s)
                if len(sg["nodes"]) != N:
                    raise RuntimeError(f"{s}: 節點數 {len(sg['nodes'])} != N{N}")
                names = [n["name"] for n in sg["nodes"]]
                if not set(names) <= movable | set(F.BYSTANDER):
                    raise RuntimeError(f"{s}: 場景圖物體不在池內")
                idl = SN.ids(sg)
                on0 = {(a, b) for a in range(N) for b in range(N) if sg["on"][a][b]}
                for b in range(N):
                    if names[b] not in btypes:
                        continue
                    for a in range(N):
                        if a == b or (a, b) in on0:
                            continue
                        cond = ("A_under_B" if (b, a) in on0 else
                                "both_covered" if any(y == a for _, y in on0) and any(y == b for _, y in on0) else
                                "B_covered" if any(y == b for _, y in on0) else
                                "A_covered" if any(y == a for _, y in on0) else "both_clear")
                        cell = f"{g}|{cond}|N{N}"
                        ref = T2.ref_plan(a, b, on0)
                        picks = [int(st["target"][1:]) for st in ref if st["action"] == "pick"]
                        if picks[-1] != a:
                            raise RuntimeError(f"{s}: 參考解最後 pick 不是 A")
                        if any(names[x] not in movable for x in picks):
                            dropped[(cell, "pick_not_movable")] += 1; continue
                        desc, b_ok, nm = P1.describe(sg, a, b)
                        if not b_ok:
                            dropped[(cell, "b_name_dup")] += 1; continue
                        appl = [t for t in TYPES if t in desc]
                        if not appl:
                            dropped[(cell, "no_desc")] += 1; continue
                        typ = appl[h(f"{SEED}|desc|{s}|{a}|{b}") % len(appl)]
                        d = desc[typ]
                        if P1.resolve(sg, typ, d, a) != {a}:
                            raise RuntimeError(f"{s} {typ} 描述未唯一指到 A：{d}")
                        instr = f"Put {d['text']} on the {nm[b]}."
                        if re.search(r"\bO\d+\b", instr):
                            raise RuntimeError(f"指令含 ID：{instr}")
                        anc = [d["anchor"]] if isinstance(d.get("anchor"), int) else d.get("anchor", [])
                        for u in [nm[a]] * (typ == "name") + [nm[b]] + [nm[x] for x in anc]:
                            if f"the {u}" not in instr or nm.count(u) != 1:
                                raise RuntimeError(f"指令名稱 {u!r} 不在指令或不唯一：{instr}")
                        type_cnt[(cell, typ)] += 1
                        cells.setdefault(cell, []).append(dict(
                            group=g, scene=s, a=a, b=b, name_a=names[a], name_b=names[b], id_a=idl[a], id_b=idl[b], condition=cond, n_obj=N,
                            applicable_types=appl, type=typ, desc=d, instruction=instr, ref_plan=ref,
                            key=hashlib.sha256(f"{SEED}|{s}|{a}|{b}".encode()).hexdigest()))
    for c in cells.values():
        c.sort(key=lambda t: t["key"])
    all_cells = [f"{g}|{c}|N{n}" for g in GROUPS for c in CONDS for n in (3, 4, 5, 6)]
    size = {c: len(cells.get(c, [])) for c in all_cells}
    drop = {c: {r: dropped[(c, r)] for r in ("pick_not_movable", "b_name_dup", "no_desc")} for c in all_cells}
    tcnt = {c: {t: type_cnt[(c, t)] for t in TYPES} for c in all_cells}
    OUT.parent.mkdir(parents=True, exist_ok=False)
    meta = dict(script="llm_label/experiments/task_design_20261115/candidates_formal.py",
                built=datetime.datetime.now().isoformat(timespec="seconds"), seed=SEED, rule=__doc__,
                movable=list(F.MOVABLE), bystander=list(F.BYSTANDER), b_types=list(F.B_TYPES), scene_graph_root=SG_ROOT,
                n_scenes=n_scenes, scene_graph_sha256=sg_sha, cell_sizes=size, dropped=drop, type_counts=tcnt,
                n_candidates=sum(size.values()))
    OUT.write_text(json.dumps(dict(build_meta=meta, cells=cells), indent=1, ensure_ascii=False))
    print("cell\tcand\tpick_not_movable\tb_name_dup\tno_desc\t" + "\t".join(TYPES))
    for c in all_cells:
        print(c, size[c], *drop[c].values(), *tcnt[c].values(), sep="\t")
    print("total", sum(size.values()))


if __name__ == "__main__":
    main()
