#!/home/cho/.pyenv/versions/llava/bin/python3
"""t2_candidates_strat.py — T2「Put A on B」分層抽題的候選母體與固定順序（使用者 2026-11-10：k=10、可重現、加題往後接）。
母體：全部 stkb 場景（data/labels/stkb/{3,4,5,6}，1562 場），場景圖 data/eval/llm_label_sg_stkb_world（build_sg_stkb_world.py）。
出題規則同 t2_tasks_g17.py（指令、條件、參考解直接 import 該檔函式），唯一差別：底座種類 bases 改由全部 1562 場 GT on 中曾為支撐物者算出
（原為 55 場）。格子＝條件（5）× 物體數 N（stkb3–6）。
順序：每題 key = sha256(f"{SEED}|{scene}|{a}|{b}")，格內依 key 由小到大；每題位置只由自己決定。篩題照此順序、湊滿 k 題可行即停；
加題（k 變大）從停下處往後接，前面不變。前提：母體、bases、場景圖檔、篩題程式不變。
輸出：data/eval/llm_label_tasks_t2_stkb_strat/candidates.json（已存在則 raise）。
"""
import datetime
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava as PL                       # noqa: E402
import t2_tasks_g17 as T2                     # noqa: E402

SEED = 42
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"
OUT = REPO / "data" / "eval" / "llm_label_tasks_t2_stkb_strat" / "candidates.json"
CONDS = ("both_clear", "A_covered", "B_covered", "A_under_B", "both_covered")


def key(sc, a, b):
    return hashlib.sha256(f"{SEED}|{sc}|{a}|{b}".encode()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    sc = sorted(p.name for g in (3, 4, 5, 6) for p in (REPO / "data" / "labels" / "stkb" / str(g)).iterdir() if p.is_dir())
    if len(sc) != 1562:
        raise RuntimeError(f"stkb 場景數 {len(sc)} != 1562")
    sgs = {}
    for s in sc:
        sg = json.loads((SG_ROOT / s / "scene_graph.json").read_text())
        if sg["build_meta"]["script"] != "llm_label/build_sg_stkb_world.py" or "left_right" not in sg:
            raise RuntimeError(f"{s}: 場景圖不是 build_sg_stkb_world.py 產的")
        sgs[s] = sg
    bases = sorted({sg["nodes"][b]["name"] for sg in sgs.values() for a in range(len(sg["nodes"])) for b in range(len(sg["nodes"]))
                    if sg["on"][a][b]})
    cells = {}
    for s in sc:
        sg = sgs[s]; N = len(sg["nodes"])
        on0 = {(a, b) for a in range(N) for b in range(N) if sg["on"][a][b]}
        for b in range(N):
            if sg["nodes"][b]["name"] not in bases:
                continue
            for a in range(N):
                if a == b or (a, b) in on0:
                    continue
                cond = ("A_under_B" if (b, a) in on0 else
                        "both_covered" if any(y == a for _, y in on0) and any(y == b for _, y in on0) else
                        "B_covered" if any(y == b for _, y in on0) else
                        "A_covered" if any(y == a for _, y in on0) else "both_clear")
                t = dict(scene=s, a=a, b=b, name_a=sg["nodes"][a]["name"], name_b=sg["nodes"][b]["name"], condition=cond, n_obj=N,
                         instruction=T2.TMPL.format(a=a, b=b, na=PL.gt_noun(sg["nodes"][a]["name"]), nb=PL.gt_noun(sg["nodes"][b]["name"])),
                         ref_plan=T2.ref_plan(a, b, on0), key=key(s, a, b))
                cells.setdefault(f"{cond}|N{N}", []).append(t)
    for c in cells.values():
        c.sort(key=lambda t: t["key"])
    OUT.parent.mkdir(parents=True, exist_ok=False)
    size = {f"{c}|N{n}": len(cells.get(f"{c}|N{n}", [])) for c in CONDS for n in (3, 4, 5, 6)}
    meta = dict(script="llm_label/t2_candidates_strat.py", built=datetime.datetime.now().isoformat(timespec="seconds"), seed=SEED,
                order="格內依 sha256(f'{seed}|{scene}|{a}|{b}') 由小到大", scene_graph_root=str(SG_ROOT.relative_to(REPO)),
                n_scenes=len(sc), bases=bases, n_bases=len(bases), cell_sizes=size, n_candidates=sum(size.values()),
                rule="同 t2_tasks_g17：B 種類∈bases、A≠B、on[A][B]=0；條件定義同；bases 由全部 1562 場算（原 55 場）", template=T2.TMPL)
    OUT.write_text(json.dumps(dict(build_meta=meta, cells=cells), indent=1, ensure_ascii=False))
    print(json.dumps({k: meta[k] for k in ("n_scenes", "n_bases", "n_candidates")}, ensure_ascii=False))
    print("條件\tN3\tN4\tN5\tN6")
    for c in CONDS:
        print(c, *[size[f"{c}|N{n}"] for n in (3, 4, 5, 6)], sep="\t")


if __name__ == "__main__":
    main()
