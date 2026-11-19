"""describe_v2.py — A 的描述（name/support/direction/conj/neg）改讀 GT 場景圖 v2 的方向矩陣（使用者 2026-11-17 確認）。
抄自 llm_label/sp_tasks_p1.py 的 describe／resolve（2026-11-11 版；該檔不改），差別只有兩處：
  (1) 方向來源：v2 場景圖的 front_back／left_right 矩陣（sg_dir_sv.directions：只在桌面層物體之間、每對只給前後或左右其一、無門檻），
      不再用 plan_llava_g17.dir_states（3 cm 死區、所有物體）。
      front_back[i][x]=1 → in_front_of(x)、=2 → behind(x)；left_right[i][x]=1 → left_of(x)、=2 → right_of(x)。
  (2) direction／conj／neg 三類要求 A 與錨點都是桌面層物體（不在任何物體上面）。理由：疊在上面的物體在 v2 沒有方向，
      neg 會把它當成「不在 X 的某方向」而可能描述錯（使用者 2026-11-17 確認）。name／support 不受影響。
其餘（類別順序、錨點 ∉ {A, B}、名稱唯一、固定順序取第一個、conj 兩條件各自不唯一）與 sp_tasks_p1 一字不差。
兩條路徑：describe 經 states_v2（字串狀態，同 sg_json 的形式）；resolve 直接讀 on／方向矩陣（獨立路徑）。
輸入：v2 場景圖 dict（data/eval/llm_label_sg_gt_v2/<scene>/scene_graph.json）。不寫檔。
"""
import itertools
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava as PL                       # noqa: E402

SUP = ("ontop_of", "under")
DIRS = ("left_of", "right_of", "in_front_of", "behind")
PHRASE = {"ontop_of": "on top of", "under": "under", "left_of": "to the left of", "right_of": "to the right of",
          "in_front_of": "in front of", "behind": "behind"}
DIR_CODE = {"in_front_of": ("front_back", 1), "behind": ("front_back", 2), "left_of": ("left_right", 1), "right_of": ("left_right", 2)}
SCRIPT = "llm_label/experiments/task_design_20261115/build_sg_gt_v2.py"


def check_sg(sg):
    if sg["build_meta"]["script"] != SCRIPT:
        raise RuntimeError(f"{sg['scene']}: 不是 GT 場景圖 v2（{sg['build_meta']['script']}）")


def table_level(sg):
    N = len(sg["nodes"])
    t = [i for i in range(N) if not any(sg["on"][i])]
    if t != sg["build_meta"]["table_level"]:
        raise RuntimeError(f"{sg['scene']}: 桌面層 {t} != build_meta {sg['build_meta']['table_level']}")
    return set(t)


def states_v2(sg):
    """{k: set(狀態字串)}，形式同 plan_llava_g17.sg_json 的 state（ontop_of/under/方向(O<j>)）。"""
    N = len(sg["nodes"]); on = sg["on"]; out = {}
    for i in range(N):
        s = {f"ontop_of(O{b})" for b in range(N) if on[i][b]} | {f"under(O{z})" for z in range(N) if on[z][i]}
        for j in range(N):
            for r, (m, v) in DIR_CODE.items():
                if sg[m][i][j] == v:
                    s.add(f"{r}(O{j})")
        out[i] = s
    return out


def describe(sg, a, b):
    check_sg(sg)
    S, N = states_v2(sg), len(sg["nodes"])
    T = table_level(sg)
    nm = [PL.gt_noun(n["name"]) for n in sg["nodes"]]
    cnt = Counter(nm)
    uniq_name = {k for k in range(N) if cnt[nm[k]] == 1}
    anchors = [x for x in range(N) if x not in (a, b) and x in uniq_name]
    d_anchors = [x for x in anchors if x in T] if a in T else []
    has = lambda i, r, x: f"{r}(O{x})" in S[i]
    out = {}
    if a in uniq_name:
        out["name"] = dict(text=f"the {nm[a]}")
    for r, x in ((r, x) for r in SUP for x in anchors):
        if [i for i in range(N) if i != x and has(i, r, x)] == [a]:
            out["support"] = dict(rel=r, anchor=x, text=f"the object {PHRASE[r]} the {nm[x]}"); break
    for r, x in ((r, x) for r in DIRS for x in d_anchors):
        if [i for i in range(N) if i != x and has(i, r, x)] == [a]:
            out["direction"] = dict(rel=r, anchor=x, text=f"the object {PHRASE[r]} the {nm[x]}"); break
    rels = [(r, x) for r in DIRS for x in d_anchors if has(a, r, x)]
    for (r1, x1), (r2, x2) in itertools.combinations(rels, 2):
        if x1 == x2:
            continue
        w1 = [i for i in range(N) if has(i, r1, x1)]; w2 = [i for i in range(N) if has(i, r2, x2)]
        if len(w1) > 1 and len(w2) > 1 and [i for i in w1 if i in w2] == [a]:
            out["conj"] = dict(rel=[r1, r2], anchor=[x1, x2],
                               text=f"the object that is {PHRASE[r1]} the {nm[x1]} and {PHRASE[r2]} the {nm[x2]}"); break
    for r, x in ((r, x) for r in DIRS for x in d_anchors):
        if [i for i in range(N) if i != x and not has(i, r, x)] == [a]:
            out["neg"] = dict(rel=r, anchor=x, text=f"the only object other than the {nm[x]} that is not {PHRASE[r]} the {nm[x]}"); break
    return out, (b in uniq_name), nm


def resolve(sg, typ, d, a):
    """獨立解析：直接讀 on 與 front_back／left_right 矩陣（不經 states_v2），回傳符合描述的節點集合。"""
    N = len(sg["nodes"]); on = sg["on"]

    def rel(i, r, x):
        if r == "ontop_of":
            return bool(on[i][x])
        if r == "under":
            return bool(on[x][i])
        m, v = DIR_CODE[r]
        return sg[m][i][x] == v
    if typ == "name":
        return {i for i in range(N) if PL.gt_noun(sg["nodes"][i]["name"]) == PL.gt_noun(sg["nodes"][a]["name"])}
    if typ in ("support", "direction"):
        return {i for i in range(N) if i != d["anchor"] and rel(i, d["rel"], d["anchor"])}
    if typ == "conj":
        return {i for i in range(N) if all(rel(i, r, x) for r, x in zip(d["rel"], d["anchor"]))}
    if typ == "neg":
        return {i for i in range(N) if i != d["anchor"] and not rel(i, d["rel"], d["anchor"])}
    raise ValueError(typ)
