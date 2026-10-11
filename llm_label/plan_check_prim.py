#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_prim.py — 高階 pick/place 依固定模板展開成基本動作，逐基本動作做符號檢查 + BFS 最短計畫

使用者定案（2026-10-12）：LLM 只輸出 pick / place（動作集限定這兩個）；程式依固定模板展開；
  只有「接近物體 / 到達物體」帶視角；預備點 = 重心正上方、離桌面 PREP_Z = 0.35 m（接近工作空間邊界）。
  展開：
    pick(X, V)       → move_above(X, V) → open → descend(X, V) → close → lift
    place(X, table)  → move_above(L) → descend(L) → open → lift        （L = 桌上空位，第一版空位一律視為存在）
狀態：ee ∈ {home, above(X), at(X), above(L), at(L)}、grip ∈ {open, closed}、hold、on、blk(V,A,B)、placed、view
  初始：ee=home、grip=closed、hold=None、on/blk 取自 scene_graph.json（GT）。
基本動作前置條件 / 效果（使用者給定；open 單一定義、依狀態判斷）：
  move_above(X,V) / move_above(L)：無前置；ee → above(·)，記錄 view=V
  open   ：若 hold=Y → 須 ee=at(L)（下探到放置點）；效果 hold=None、placed(Y,L)。hold=None → 無前置。grip → open
  descend(X,V)：ee=above(X)、grip=open → ee=at(X)
  descend(L)  ：ee=above(L)、hold=該 place 的 X → ee=at(L)
  close  ：ee=at(X)、grip=open、clear(X)、accessible_V(X)（V=該 pick 的視角，無 Z 使 blk(V,Z,X)）、in_workspace(X)
           效果 hold=X、grip=closed、刪 on(X,·)、刪所有視角 blk(·,X,·)
  lift   ：ee ∈ {at(X), at(L)} → above(·)
  in_workspace(X) ⟺ ‖X 重心 − WS_CENTER‖ ≤ WS_R（工作空間球：球心 (0.35,0,0)、半徑 0.35 m；HANDOVER/PIPELINE.md）
  放下後 X 不產生新 on/blk（放置後幾何未建模，限制）。預備點可達性（IK）不檢查。
拿起任務成功條件：結束時 hold=目標 且 ee=above(目標)。
回饋：指出高階步、失敗的基本動作、違反條件；clear 違規附「pick O<z> and place it on the table first」。
最短計畫：同規則 BFS（動作 = 所有 pick(X,V) + place(X,table)），回傳高階步數與基本動作數。
純 Python（json/numpy 不需），llava / webots_visual_hull 兩環境皆可 import。
"""
import collections
import json
import math
import re

ACTIONS = ("pick", "place")
PREP_Z = 0.35
WS_CENTER = (0.35, 0.0, 0.0)
WS_R = 0.35
L = "table"


def load_sg(path):
    sg = json.loads(open(path).read())
    N = len(sg["nodes"])
    on = frozenset((a, b) for a in range(N) for b in range(N) if sg["on"][a][b])
    blk = frozenset((v, a, b) for v in sg["views"] for a in range(N) for b in range(N) if sg["blocks_access"][v][a][b])
    # state = (ee, grip, hold, on, blk, placed, view)
    return sg, (("home",), "closed", None, on, blk, frozenset(), None)


def in_ws(sg, x):
    return math.dist(sg["nodes"][x]["centroid_m"], WS_CENTER) <= WS_R


def expand(a, x, v):
    if a == "pick":
        return [("move_above", x, v), ("open", None, None), ("descend", x, v), ("close", x, None), ("lift", None, None)]
    return [("move_aboveL", x, None), ("descendL", x, None), ("open", None, None), ("lift", None, None)]


def prim(state, p, x, v, sg):
    """回傳 (新狀態, None) 或 (None, 違反說明)。"""
    ee, grip, hold, on, blk, placed, view = state
    if p == "move_above":
        return (("above", x), grip, hold, on, blk, placed, v), None
    if p == "move_aboveL":
        return (("aboveL", L), grip, hold, on, blk, placed, view), None
    if p == "open":
        if hold is not None:
            if ee != ("atL", L):
                return None, f"violates open: holding O{hold} but not at a placement point"
            return (ee, "open", None, on, blk, placed | {(hold, L)}, view), None
        return (ee, "open", hold, on, blk, placed, view), None
    if p == "descend":
        if ee != ("above", x):
            return None, f"violates descend: end effector is not above O{x}"
        if grip != "open":
            return None, "violates descend: gripper is not open"
        return (("at", x), grip, hold, on, blk, placed, view), None
    if p == "descendL":
        if ee != ("aboveL", L):
            return None, "violates descend: end effector is not above the placement point"
        if hold != x:
            return None, f"violates in_gripper(O{x})" + (" because the gripper is empty" if hold is None
                                                           else f" because O{hold} is in the gripper")
        return (("atL", L), grip, hold, on, blk, placed, view), None
    if p == "close":
        if ee != ("at", x) or grip != "open":
            return None, "violates close: gripper is not open at the object"
        tops = sorted(z for z, y in on if y == x)
        if tops:
            return None, (f"violates clear(O{x}) because " + ", ".join(f"on(O{z},O{x})" for z in tops)
                          + "; " + ", ".join(f"pick O{z} and place it on the table" for z in tops) + " first")
        bl = sorted(z for vv, z, y in blk if vv == view and y == x)
        if bl:
            return None, (f"violates accessible(O{x}) in {view} because "
                          + ", ".join(f"blocks_access(O{z},O{x}) in {view}" for z in bl))
        if not in_ws(sg, x):
            return None, f"violates in_workspace(O{x})"
        return (ee, "closed", x, frozenset(t for t in on if t[0] != x),
                frozenset(t for t in blk if t[1] != x), placed, view), None
    if p == "lift":
        if ee[0] == "at":
            return (("above", ee[1]), grip, hold, on, blk, placed, view), None
        if ee[0] == "atL":
            return (("aboveL", L), grip, hold, on, blk, placed, view), None
        return None, "violates lift: end effector is not at an object or placement point"
    raise ValueError(p)


def _node(s, N):
    m = re.fullmatch(r"O(\d+)", s) if isinstance(s, str) else None
    return int(m.group(1)) if m and int(m.group(1)) < N else None


def run_high(state, a, x, v, sg):
    for p, px, pv in expand(a, x, v):
        state, err = prim(state, p, px, pv, sg)
        if err:
            return None, p, err
    return state, None, None


def check(plan, sg, state, target):
    """plan: LLM 解析出的 list（或 None）。回傳 dict(feasible, n_high, n_prim, fail_step, feedback, prims)。"""
    N, views = len(sg["nodes"]), set(sg["views"])
    if not isinstance(plan, list) or not plan:
        return dict(feasible=False, n_high=None, n_prim=None, fail_step=None, prims=None,
                    feedback='output is not a non-empty JSON list under key "plan"')
    prims = []
    for i, st in enumerate(plan):
        fmt = None
        if not isinstance(st, dict):
            fmt = "step is not a JSON object"
        elif st.get("action") not in ACTIONS:
            fmt = f"action {st.get('action')!r} is not allowed; allowed actions: {', '.join(ACTIONS)}"
        elif _node(st.get("target"), N) is None:
            fmt = f"unknown target {st.get('target')!r}; allowed: " + ", ".join(f"O{k}" for k in range(N))
        elif st["action"] == "pick" and st.get("view") not in views:
            fmt = f"unknown view {st.get('view')!r}"
        elif st["action"] == "place" and st.get("destination") != L:
            fmt = f"destination must be \"{L}\", got {st.get('destination')!r}"
        if fmt:
            return dict(feasible=False, n_high=None, n_prim=None, fail_step=i, prims=prims,
                        feedback=f"step {i + 1}: {fmt}")
        a, x = st["action"], _node(st["target"], N)
        v = st.get("view") if a == "pick" else None
        desc = f"pick(O{x}, {v})" if a == "pick" else f"place(O{x}, {L})"
        new, p, err = run_high(state, a, x, v, sg)
        if err:
            return dict(feasible=False, n_high=None, n_prim=None, fail_step=i, prims=prims,
                        feedback=f"step {i + 1}: {desc} fails at {p}: {err}")
        prims += [f"{pp[:-1]}({L})" if pp.endswith("L") else
                  f"{pp}({'' if px is None else f'O{px}'}{'' if pv is None else ', ' + pv})"
                  for pp, px, pv in expand(a, x, v)]
        state = new
    if not (state[2] == target and state[0] == ("above", target)):
        held = f"it holds O{state[2]}" if state[2] is not None else "it is empty"
        return dict(feasible=False, n_high=len(plan), n_prim=len(prims), fail_step=len(plan), prims=prims,
                    feedback=f"after the last step the gripper does not hold the target O{target} "
                             f"lifted above it ({held})")
    return dict(feasible=True, n_high=len(plan), n_prim=len(prims), fail_step=None, prims=prims, feedback=None)


def optimal_len(sg, state, target, max_depth=8):
    """BFS 最少高階步數使 hold=目標 且 ee=above(目標)；回傳 (n_high, n_prim)。不可達 → raise。"""
    N, views = len(sg["nodes"]), sg["views"]
    acts = [("pick", x, v) for x in range(N) for v in views] + [("place", x, None) for x in range(N)]
    seen, q = {state}, collections.deque([(state, 0, 0)])
    while q:
        s, d, np_ = q.popleft()
        if s[2] == target and s[0] == ("above", target):
            return d, np_
        if d >= max_depth:
            continue
        for a, x, v in acts:
            t, _, _ = run_high(s, a, x, v, sg)
            if t is not None and t not in seen:
                seen.add(t); q.append((t, d + 1, np_ + len(expand(a, x, v))))
    raise ValueError(f"target O{target} 在 {max_depth} 高階步內不可達")


if __name__ == "__main__":
    # 自我測試：stkb3_scene0001（O1 sugar_box on O0 pudding_box；12 視角 O1 擋 O0；O2 cups 不被擋）
    import sys
    sg, s0 = load_sg(sys.argv[1] if len(sys.argv) > 1 else
                     "data/eval/llm_label_sg_perview/stkb3_scene0001/scene_graph.json")
    v = sg["views"][0]
    P = lambda x: {"action": "pick", "target": f"O{x}", "view": v}
    Q = lambda x: {"action": "place", "target": f"O{x}", "destination": "table"}
    cases = [
        ([P(0)], 0, False, "clear"),
        ([P(1), Q(1), P(0)], 0, True, None),
        ([P(1), P(0)], 0, False, "violates open"),            # 拿著 O1 在 O0 上方開夾爪
        ([P(2)], 2, True, None),
        ([P(2), Q(2)], 2, False, "does not hold"),           # 拿起後又放下
        ([Q(2)], 2, False, "in_gripper"),
        ([{"action": "remove", "target": "O1", "view": v}], 1, False, "not allowed"),
        (None, 0, False, "JSON"),
    ]
    for plan, tgt, exp, kw in cases:
        r = check(plan, sg, s0, tgt)
        ok = r["feasible"] == exp and (kw is None or kw in r["feedback"])
        print("OK " if ok else "BAD", r["feasible"], r["feedback"], r["prims"] if r["feasible"] else "")
        assert ok
    print("optimal (n_high, n_prim):", [optimal_len(sg, s0, t) for t in range(len(sg["nodes"]))])
