#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check.py — 每視角場景圖上的符號計畫檢查器（SayPlan 式 scene graph simulator）+ BFS 最短計畫

依據 plan/plan_check_schema.md §3–§4，並含使用者 2026-10-11 同意的擴充：
  每一步 = 動作 + 目標 + 視角（+ 目的地）；grasp 的 accessible 改為「該步所選視角 V」下判定。
純 Python（只用 json），llava / webots_visual_hull 兩環境皆可 import。

狀態：on ⊂ {(A,B)}（全局）、blk ⊂ {(V,A,B)}（blocks_access[V][A][B]=1：V 下 A 擋 B）、holding ∈ {None, X}
動作（節點以 "O<id>" 指涉，id = scene_graph.json nodes[].id = gt.json objects_full 索引）：
  grasp(X, V)
    precond: gripper_empty；clear(X) ⟺ ¬∃Z on(Z,X)；accessible_V(X) ⟺ ¬∃Z blk(V,Z,X)
    effect : holding=X；刪 on(X,·)；刪所有視角的 blk(·,X,·)（X 離開 → 不再擋任何物體）
  place(X, table, V)
    precond: holding == X；destination == "table"（第一版唯一目的地，空位一律視為存在）
    effect : holding=None。放下後 X 不產生新 on/blk（放置後幾何未建模，限制）。V 只記錄不檢查。
  remove(X, V) ≜ grasp(X, V) + place(X, table, V)（schema 衍生動作；計長 2 步）
格式違規（非 dict、缺欄、動作名/節點/視角不存在、place 目的地非 table）→ 不可行，回饋原因。
目標條件：計畫執行完 holding == 目標，否則不可行（回饋「結束時未拿著目標」）。
回饋文字（英文，給 LLM）：clear 違規照 schema §4 例附「remove ... first」；accessible 違規只列違反條件與擋住者（使用者選項一）。

最短計畫：同一套規則 BFS（動作集 = 所有 grasp(X,V) + place(X,table)），回傳原子步數（grasp/place 各 1）。
"""
import collections
import json
import re

ACTIONS = ("grasp", "place", "remove")


def load_sg(path):
    sg = json.loads(open(path).read())
    N = len(sg["nodes"])
    on = {(a, b) for a in range(N) for b in range(N) if sg["on"][a][b]}
    blk = {(v, a, b) for v in sg["views"] for a in range(N) for b in range(N) if sg["blocks_access"][v][a][b]}
    return sg, (frozenset(on), frozenset(blk), None)


def _grasp(state, x, v, N):
    on, blk, hold = state
    if hold is not None:
        return None, f"violates gripper_empty because O{hold} is in the gripper"
    tops = sorted(z for z, y in on if y == x)
    if tops:
        return None, (f"violates clear(O{x}) because " + ", ".join(f"on(O{z},O{x})" for z in tops)
                      + "; remove " + ", ".join(f"O{z}" for z in tops) + " first")
    bl = sorted(z for vv, z, y in blk if vv == v and y == x)
    if bl:
        return None, (f"violates accessible(O{x}) in {v} because "
                      + ", ".join(f"blocks_access(O{z},O{x}) in {v}" for z in bl))
    return (frozenset((a, b) for a, b in on if a != x), frozenset(t for t in blk if t[1] != x), x), None


def _place(state, x):
    on, blk, hold = state
    if hold != x:
        return None, f"violates in_gripper(O{x})" + (" because the gripper is empty" if hold is None
                                                       else f" because O{hold} is in the gripper")
    return (on, blk, None), None


def _node(s, N):
    m = re.fullmatch(r"O(\d+)", s) if isinstance(s, str) else None
    return int(m.group(1)) if m and int(m.group(1)) < N else None


def check(plan, sg, state, target):
    """plan: LLM 解析出的 list（或 None = JSON 解析失敗）。回傳 dict(feasible, n_atomic, fail_step, feedback)。"""
    N, views = len(sg["nodes"]), set(sg["views"])
    if not isinstance(plan, list) or not plan:
        return dict(feasible=False, n_atomic=None, fail_step=None,
                    feedback='output is not a non-empty JSON list under key "plan"')
    n_atomic = 0
    for i, st in enumerate(plan):
        fmt = None
        if not isinstance(st, dict):
            fmt = "step is not a JSON object"
        elif st.get("action") not in ACTIONS:
            fmt = f"unknown action {st.get('action')!r}; allowed: {', '.join(ACTIONS)}"
        elif _node(st.get("target"), N) is None:
            fmt = f"unknown target {st.get('target')!r}; allowed: " + ", ".join(f"O{k}" for k in range(N))
        elif st.get("view") not in views:
            fmt = f"unknown view {st.get('view')!r}"
        elif st["action"] in ("place", "remove") and st.get("destination") != "table":
            fmt = f"destination must be \"table\", got {st.get('destination')!r}"
        if fmt:
            return dict(feasible=False, n_atomic=None, fail_step=i, feedback=f"step {i + 1}: {fmt}")
        a, x, v = st["action"], _node(st["target"], N), st["view"]
        desc = f"{a}(O{x}, {v})" if a == "grasp" else f"{a}(O{x}, table, {v})"
        if a in ("grasp", "remove"):
            state, err = _grasp(state, x, v, N)
            if err:
                return dict(feasible=False, n_atomic=None, fail_step=i, feedback=f"step {i + 1}: {desc} {err}")
            n_atomic += 1
        if a in ("place", "remove"):
            state, err = _place(state, x)
            if err:
                return dict(feasible=False, n_atomic=None, fail_step=i, feedback=f"step {i + 1}: {desc} {err}")
            n_atomic += 1
    if state[2] != target:
        return dict(feasible=False, n_atomic=n_atomic, fail_step=len(plan),
                    feedback=f"after the last step the gripper does not hold the target O{target}"
                             + (f" (it holds O{state[2]})" if state[2] is not None else " (it is empty)"))
    return dict(feasible=True, n_atomic=n_atomic, fail_step=None, feedback=None)


def optimal_len(sg, state, target, max_depth=12):
    """BFS 最少原子步數使 holding == target；超過 max_depth 不可達 → raise（GT 圖不該發生）。"""
    N, views = len(sg["nodes"]), sg["views"]
    seen, q = {state}, collections.deque([(state, 0)])
    while q:
        s, d = q.popleft()
        if s[2] == target:
            return d
        if d >= max_depth:
            continue
        nxt = [_grasp(s, x, v, N)[0] for x in range(N) for v in views] + [_place(s, x)[0] for x in range(N)]
        for t in nxt:
            if t is not None and t not in seen:
                seen.add(t); q.append((t, d + 1))
    raise ValueError(f"target O{target} 在 {max_depth} 步內不可達")


if __name__ == "__main__":
    # 自我測試：stkb3_scene0001（O1 sugar_box on O0 pudding_box；12 視角 O1 擋 O0）
    import sys
    sg, s0 = load_sg(sys.argv[1] if len(sys.argv) > 1 else
                     "data/eval/llm_label_sg_perview/stkb3_scene0001/scene_graph.json")
    v = sg["views"][0]
    cases = [
        ([{"action": "grasp", "target": "O0", "view": v}], 0, False),
        ([{"action": "remove", "target": "O1", "view": v, "destination": "table"},
          {"action": "grasp", "target": "O0", "view": v}], 0, True),
        ([{"action": "grasp", "target": "O1", "view": v},
          {"action": "place", "target": "O1", "view": v, "destination": "table"},
          {"action": "grasp", "target": "O0", "view": v}], 0, True),
        ([{"action": "grasp", "target": "O1", "view": v}, {"action": "grasp", "target": "O0", "view": v}], 0, False),
        ([{"action": "grasp", "target": "O2", "view": v}], 0, False),
        ([{"action": "grasp", "target": "O9", "view": v}], 0, False),
        (None, 0, False),
    ]
    for plan, tgt, exp in cases:
        r = check(plan, sg, s0, tgt)
        print(("OK " if r["feasible"] == exp else "BAD"), r)
        assert r["feasible"] == exp
    print("optimal:", [optimal_len(sg, s0, t) for t in range(len(sg["nodes"]))])
