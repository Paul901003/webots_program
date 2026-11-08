#!/home/cho/.pyenv/versions/llava/bin/python3
"""t2_tasks_g17.py — 產生 g17 T2 題目「Put A on B」（使用者 2026-11-08 確認 g17 規格）。

場景：正式結果 g12 的 55 場（data/eval/llm_label_plan_stkb{3,4,5,6}_final_8b/ 下的場景目錄），場景圖 llm_label_sg_perview（GT）。
底座 B 的物體種類：這 55 場的 GT on 關係裡，至少一次作為支撐物（on[a][b]=1 的 b）的物體名稱（出題用，LLM 不知道）。
組合 (A, B)：B 的種類在底座集合、A ≠ B、A 原本不在 B 上（on[A][B]=0）。不依可夾性過濾（全部題目都跑 LLM；參考解結果另存）。
指令：Put O{a} ({A}) on O{b} ({B}). The task is done when O{a} is ontop_of O{b}.
參考解（存在每題，供報告第二種分母）：由上往下把 A 上面、B 上面的東西搬到桌上（遞迴，先移最上層），再 pick A、place(A, B)。
輸出：data/eval/llm_label_tasks_t2_g17/tasks.json（已存在則 raise）。
"""
import datetime
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g11 as PC                   # noqa: E402
import plan_llava as PL                       # noqa: E402

GROUPS = (3, 4, 5, 6)
OUT = REPO / "data" / "eval" / "llm_label_tasks_t2_g17" / "tasks.json"
TMPL = "Put O{a} ({na}) on O{b} ({nb}). The task is done when O{a} is ontop_of O{b}."


def scenes():
    out = []
    for g in GROUPS:
        out += sorted(p.name for p in (REPO / "data" / "eval" / f"llm_label_plan_stkb{g}_final_8b").iterdir() if p.is_dir())
    return out


def clear_steps(x, on):
    """把 x 上面的東西由上往下搬到桌上；回傳步驟並更新 on。"""
    st = []
    for z in sorted(z for z, y in list(on) if y == x):
        if (z, x) not in on:
            continue
        st += clear_steps(z, on)
        st += [dict(action="pick", target=f"O{z}"), dict(action="place", target=f"O{z}", destination="table")]
        on.discard((z, x))
    return st


def ref_plan(a, b, on0):
    on = set(on0)
    st = clear_steps(a, on) + clear_steps(b, on)
    return st + [dict(action="pick", target=f"O{a}"), dict(action="place", target=f"O{a}", destination=f"O{b}"), dict(action="done")]


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    sc = scenes()
    if len(sc) != 55:
        raise RuntimeError(f"場景數 {len(sc)} != 55")
    sgs = {s: json.loads((PL.SG_ROOT / s / "scene_graph.json").read_text()) for s in sc}
    bases = sorted({sg["nodes"][b]["name"] for sg in sgs.values() for a in range(len(sg["nodes"])) for b in range(len(sg["nodes"]))
                    if sg["on"][a][b]})
    tasks = []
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
                tasks.append(dict(scene=s, a=a, b=b, name_a=sg["nodes"][a]["name"], name_b=sg["nodes"][b]["name"], condition=cond,
                                  instruction=TMPL.format(a=a, b=b, na=PL.gt_noun(sg["nodes"][a]["name"]), nb=PL.gt_noun(sg["nodes"][b]["name"])),
                                  ref_plan=ref_plan(a, b, on0)))
    OUT.parent.mkdir(parents=True, exist_ok=False)
    from collections import Counter
    meta = dict(script="llm_label/t2_tasks_g17.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                scenes=sc, n_scenes=len(sc), scene_graph_root=str(PL.SG_ROOT.relative_to(REPO)), bases=bases, n_tasks=len(tasks),
                by_group={f"stkb{g}": sum(t["scene"].startswith(f"stkb{g}_") for t in tasks) for g in GROUPS},
                by_condition=dict(Counter(t["condition"] for t in tasks)), template=TMPL,
                rule="B 種類∈bases（55 場 GT on 中曾為支撐物）、A≠B、on[A][B]=0；不依可夾性過濾（使用者 2026-11-08）")
    OUT.write_text(json.dumps(dict(build_meta=meta, tasks=tasks), indent=1, ensure_ascii=False))
    print(json.dumps({k: meta[k] for k in ("n_scenes", "bases", "n_tasks", "by_group", "by_condition")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
