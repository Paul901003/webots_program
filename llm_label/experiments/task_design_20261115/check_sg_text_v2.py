#!/home/cho/.pyenv/versions/llava/bin/python3
"""check_sg_text_v2.py — 規劃 prompt 場景圖文字 v2 的一致性檢查 1–3（使用者 2026-11-17 確認；不連 LLM、不需 ROS）。
對 data/eval/llm_label_tasks_formal_k20_v2/tasks.json 的 540 題（id 規則同 plan_formal_gg_v2：sp_names_formal.ids(舊場景圖, named_nodes(t))）：
  1. 只讀 sp_names_formal_v2.sg_text_v2 產生的文字（parse_states），依題目 desc（type、rel、anchor）重新解析，結果須恰好＝{A}；
     name 型：A 的 id 須是名稱 id（非 obj<數字>），且與 sp_names.ids 給的名稱 id 相同。
  2. 每個節點的 ontop_of／under 狀態（順序、內容）與舊 sp_names_formal.sg_text（舊場景圖）一字不差。
  3. 文字中的方向狀態總數＝v2 front_back、left_right 矩陣非 0 格數。
另記：同一題若用舊 sg_text，描述是否也恰好指到 A（只記數量，不斷言）。
輸出：本目錄 check_sg_text_v2.json（已存在 raise）。任何一項不符即 raise。
"""
import datetime
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(HERE))
import sp_names as SN                         # noqa: E402
import sp_names_formal as SF                  # noqa: E402
import sp_names_formal_v2 as SF2              # noqa: E402

EVAL = REPO / "data" / "eval"
TASKS = EVAL / "llm_label_tasks_formal_k20_v2" / "tasks.json"
SG_OLD = {"nb": "llm_label_sg_formal_world", "occb": "llm_label_sg_formal_world", "stkb": "llm_label_sg_stkb_world"}
OUT = HERE / "check_sg_text_v2.json"
DIRS = ("in_front_of", "behind", "left_of", "right_of")


def resolve_text(st, idl, t):
    d, typ = t["desc"], t["type"]
    ids_ = list(st)
    if ids_ != idl:
        raise RuntimeError("文字節點順序與 id 不符")
    has = lambda k, r, x: f"{r}({idl[x]})" in st[idl[k]]
    N = len(idl)
    if typ == "name":
        if re.fullmatch(r"obj\d+", idl[t["a"]]) or idl[t["a"]] != SN.ids_cache[t["scene"]][t["a"]]:
            raise RuntimeError(f"{t['scene']}: name 型 A 的 id {idl[t['a']]} 不是名稱")
        return {k for k in range(N) if idl[k] == idl[t["a"]]}
    if typ in ("support", "direction"):
        return {k for k in range(N) if k != d["anchor"] and has(k, d["rel"], d["anchor"])}
    if typ == "conj":
        return {k for k in range(N) if all(has(k, r, x) for r, x in zip(d["rel"], d["anchor"]))}
    if typ == "neg":
        return {k for k in range(N) if k != d["anchor"] and not has(k, d["rel"], d["anchor"])}
    raise ValueError(typ)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    T = json.loads(TASKS.read_text())["tasks"]
    SN.ids_cache = {}
    n_ok, old_unique, n_dir = Counter(), Counter(), 0
    for t in T:
        sc = t["scene"]
        old = json.loads((EVAL / SG_OLD[t["group"]] / sc / "scene_graph.json").read_text())
        v2 = json.loads((EVAL / "llm_label_sg_gt_v2" / sc / "scene_graph.json").read_text())
        if [n["name"] for n in old["nodes"]] != [n["name"] for n in v2["nodes"]] or old["on"] != v2["on"]:
            raise RuntimeError(f"{sc}: v2 與舊場景圖節點或 on 不同")
        SN.ids_cache[sc] = SN.ids(old)
        idl = SF.ids(old, SF.named_nodes(t))
        txt = SF2.sg_text_v2(v2, idl); st = SF2.parse_states(txt)
        txt_old = SF.sg_text(old, idl); st_old = SF2.parse_states(txt_old)
        # 1
        got = resolve_text(st, idl, t)
        if got != {t["a"]}:
            raise RuntimeError(f"{sc} {t['type']} {t['desc']}: 文字解析得 {sorted(got)} != A {t['a']}")
        n_ok[t["type"]] += 1
        old_unique[t["type"]] += resolve_text(st_old, idl, t) == {t["a"]}
        # 2
        for k in idl:
            a2 = [s for s in st[k] if s.split("(")[0] in ("ontop_of", "under")]
            a1 = [s for s in st_old[k] if s.split("(")[0] in ("ontop_of", "under")]
            if a1 != a2:
                raise RuntimeError(f"{sc} {k}: on 狀態不同 {a1} vs {a2}")
            if any(s.split("(")[0] not in ("ontop_of", "under") + DIRS for s in st[k]):
                raise RuntimeError(f"{sc} {k}: 未知狀態 {st[k]}")
        # 3
        nd = sum(1 for k in idl for s in st[k] if s.split("(")[0] in DIRS)
        nm = sum(1 for m in ("front_back", "left_right") for row in v2[m] for v in row if v)
        if nd != nm:
            raise RuntimeError(f"{sc}: 方向狀態 {nd} != 矩陣非 0 {nm}")
        n_dir += nd
    res = dict(build_meta=dict(script="llm_label/experiments/task_design_20261115/check_sg_text_v2.py",
                               built=datetime.datetime.now().isoformat(timespec="seconds"), tasks=str(TASKS.relative_to(REPO)), rule=__doc__),
               n_tasks=len(T), check1_unique_from_text_by_type=dict(n_ok), check2_on_states_identical=len(T), check3_dir_states_total=n_dir,
               old_text_also_unique_by_type=dict(old_unique))
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "build_meta"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
