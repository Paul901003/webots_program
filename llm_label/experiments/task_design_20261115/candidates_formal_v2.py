#!/home/cho/.pyenv/versions/llava/bin/python3
"""candidates_formal_v2.py — 正式出題候選母體，A 的描述改用 GT 場景圖 v2 的方向（使用者 2026-11-17 確認）。
抄自 candidates_formal.py（2026-11-16 版；該檔不改），差別：
  (1) 場景圖：data/eval/llm_label_sg_gt_v2（build_sg_gt_v2.py）。斷言與舊場景圖（nb/occb ← llm_label_sg_formal_world，
      stkb ← llm_label_sg_stkb_world）節點名稱順序相同、on 矩陣相同、質心差 ≤ 1 mm（篩題沿用舊場景圖，故須一致）。
  (2) 描述：describe_v2.describe／resolve（v2 方向矩陣；direction/conj/neg 要求 A 與錨點是桌面層）。
  (3) 排除：EXCLUDED_SCENES.json 的場景若在場景池就 raise（2026-11-17 實測兩場都不在池內）。
其餘（場景池、組合規則、條件、參考解、可搬／B 種類、描述類別抽法 sha256(f"{SEED}|desc|{scene}|{a}|{b}") % len(適用)、
  格內排序 key＝sha256(f"{SEED}|{scene}|{a}|{b}")、不出原因與判斷順序）一字不差。
一致性檢查（不符 raise）：每格 pick_not_movable、b_name_dup 計數＝舊候選 build_meta.dropped；
  新舊都保留的候選，name／support 是否適用必須相同（名稱與 on 未變）；候選 key、條件、參考解相同。
輸出：data/eval/llm_label_tasks_formal_cand_v2/candidates.json（已存在則 raise）。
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
import t2_tasks_g17 as T2                     # noqa: E402
import describe_v2 as D                       # noqa: E402

SEED = 42
EVAL = REPO / "data" / "eval"
SG_V2 = "llm_label_sg_gt_v2"
SG_OLD = {"nb": "llm_label_sg_formal_world", "occb": "llm_label_sg_formal_world", "stkb": "llm_label_sg_stkb_world"}
OLD_CAND = EVAL / "llm_label_tasks_formal_cand" / "candidates.json"
OUT = EVAL / "llm_label_tasks_formal_cand_v2" / "candidates.json"
CONDS = ("both_clear", "A_covered", "B_covered", "A_under_B", "both_covered")
TYPES = ("name", "support", "direction", "conj", "neg")
GROUPS = ("nb", "occb", "stkb")


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def load_sg(g, sc):
    raw = (EVAL / SG_V2 / sc / "scene_graph.json").read_bytes()
    sg = json.loads(raw); D.check_sg(sg)
    old = json.loads((EVAL / SG_OLD[g] / sc / "scene_graph.json").read_text())
    if sg["scene"] != sc or [n["name"] for n in sg["nodes"]] != [n["name"] for n in old["nodes"]] or sg["on"] != old["on"]:
        raise RuntimeError(f"{sc}: v2 與舊場景圖節點或 on 不同")
    dc = max(abs(p - q) for n, o in zip(sg["nodes"], old["nodes"]) for p, q in zip(n["centroid_m"], o["centroid_m"]))
    if dc > 0.001:
        raise RuntimeError(f"{sc}: 質心差 {dc} > 1 mm")
    return sg, hashlib.sha256(raw).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    F.check_b_types()
    excl = json.loads((HERE / "EXCLUDED_SCENES.json").read_text())["scenes"]
    movable, btypes = set(F.MOVABLE), set(F.B_TYPES)
    cells, dropped, sg_sha, n_scenes, type_cnt = {}, Counter(), {}, {}, Counter()
    for g in GROUPS:
        pool = F.scene_pool(g)
        n_scenes[g] = {n: len(v) for n, v in pool.items()}
        for N, scs in pool.items():
            if set(scs) & set(excl):
                raise RuntimeError(f"排除場景在場景池：{set(scs) & set(excl)}")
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
                        desc, b_ok, nm = D.describe(sg, a, b)
                        if not b_ok:
                            dropped[(cell, "b_name_dup")] += 1; continue
                        appl = [t for t in TYPES if t in desc]
                        if not appl:
                            dropped[(cell, "no_desc")] += 1; continue
                        typ = appl[h(f"{SEED}|desc|{s}|{a}|{b}") % len(appl)]
                        d = desc[typ]
                        if D.resolve(sg, typ, d, a) != {a}:
                            raise RuntimeError(f"{s} {typ} 描述未唯一指到 A：{d}")
                        for t2 in appl:
                            if D.resolve(sg, t2, desc[t2], a) != {a}:
                                raise RuntimeError(f"{s} {t2} 描述未唯一指到 A：{desc[t2]}")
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
    # 與舊候選比對
    old = json.loads(OLD_CAND.read_text())
    for c in all_cells:
        for r in ("pick_not_movable", "b_name_dup"):
            if drop[c][r] != old["build_meta"]["dropped"][c][r]:
                raise RuntimeError(f"{c} {r} {drop[c][r]} != 舊 {old['build_meta']['dropped'][c][r]}")
    oldk = {t["key"]: t for v in old["cells"].values() for t in v}
    n_common = 0
    for c, v in cells.items():
        for t in v:
            o = oldk.get(t["key"])
            if o is None:
                continue
            n_common += 1
            if (o["scene"], o["a"], o["b"], o["condition"], o["ref_plan"]) != (t["scene"], t["a"], t["b"], t["condition"], t["ref_plan"]):
                raise RuntimeError(f"{t['key']}: 候選欄位與舊版不同")
            for ty in ("name", "support"):
                if (ty in o["applicable_types"]) != (ty in t["applicable_types"]):
                    raise RuntimeError(f"{t['scene']} {t['a']} {t['b']}: {ty} 適用性與舊版不同")
    newk = {t["key"] for v in cells.values() for t in v}
    OUT.parent.mkdir(parents=True, exist_ok=False)
    meta = dict(script="llm_label/experiments/task_design_20261115/candidates_formal_v2.py",
                built=datetime.datetime.now().isoformat(timespec="seconds"), seed=SEED, rule=__doc__, describe_rule=D.__doc__,
                movable=list(F.MOVABLE), bystander=list(F.BYSTANDER), b_types=list(F.B_TYPES), scene_graph_root=SG_V2,
                old_scene_graph_root=SG_OLD, excluded=sorted(excl), n_scenes=n_scenes, scene_graph_sha256=sg_sha, cell_sizes=size,
                dropped=drop, type_counts=tcnt, n_candidates=sum(size.values()),
                vs_old=dict(old_built=old["build_meta"]["built"], n_old=len(oldk), n_new=len(newk), n_common=n_common,
                            only_old=len(set(oldk) - newk), only_new=len(newk - set(oldk))))
    OUT.write_text(json.dumps(dict(build_meta=meta, cells=cells), indent=1, ensure_ascii=False))
    print("cell\tcand\told_cand\tpick_not_movable\tb_name_dup\tno_desc\told_no_desc\t" + "\t".join(TYPES))
    for c in all_cells:
        print(c, size[c], old["build_meta"]["cell_sizes"][c], *drop[c].values(), old["build_meta"]["dropped"][c]["no_desc"], *tcnt[c].values(), sep="\t")
    print("total", sum(size.values()), "vs_old", meta["vs_old"])


if __name__ == "__main__":
    main()
