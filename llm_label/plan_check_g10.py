#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g10.py — g10 檢查器：同 plan_check_g6，唯一差異：符號違規回饋改用 HEADER 的用語（不出現 prompt 未定義的謂詞名稱）。

使用者 2026-10-28 確認：
  依據：HEADER 的 pick 定義「Only possible if the gripper holds nothing and no object is ontop_of <object>」；場景圖 state 用 ontop_of。
  回饋句（g6 → g10）：
    pick，手上有 O_h：violates gripper_empty because O_h is in the gripper → the gripper holds O_h
    pick，O_z 壓在 X 上：violates clear(X) because on(O_z,X)              → O_z is ontop_of X（多個以 ", " 串接）
    place，手上空：violates in_gripper(X) because the gripper is empty     → the gripper holds nothing
    place，手上是 O_h：violates in_gripper(X) because O_h is in the gripper → the gripper holds O_h
    拿已放到桌上的物體、幾何、Task、格式錯誤：不變。
其餘（動作集、格式檢查、幾何檢查與回饋篩選、Task 回饋）全部同 plan_check_g6 / plan_check_llm3（import 沿用，不改舊檔）。
"""
import json
from pathlib import Path

import plan_check_g6 as P6

OracleProc, Oracle, load_sg, ACTIONS, L = P6.OracleProc, P6.Oracle, P6.load_sg, P6.ACTIONS, P6.L
_node, _str = P6._node, P6._str


def step(state, a, x, oracle):
    """同 P6.step，只改四種符號違規的原因文字。"""
    hold, on, present = state
    if a == "pick":
        if hold is not None:
            return None, (f"the gripper holds O{hold}", None)
        tops = sorted(z for z, y in on if y == x)
        if tops:
            return None, (", ".join(f"O{z} is ontop_of O{x}" for z in tops), None)
    if a == "place" and hold != x:
        return None, ("the gripper holds nothing" if hold is None else f"the gripper holds O{hold}", None)
    return P6.step(state, a, x, oracle)


def check(plan, sg, state, target, oracle):
    """同 P6.check（逐行相同），只把 step 換成本檔的 step。"""
    N = len(sg["nodes"])
    base = dict(feasible=False, infeasible_declared=False, n_high=None)
    if not isinstance(plan, list) or not plan:
        return dict(base, fail_step=None, fail_kind="JSON", feedback='output has no non-empty JSON list under key "plan"')
    for i, st in enumerate(plan):
        fmt = None
        if not isinstance(st, dict):
            fmt = "step is not a JSON object"
        elif st.get("action") not in ACTIONS:
            fmt = f"action {st.get('action')!r} is not allowed; allowed actions: {', '.join(ACTIONS)}"
        elif st["action"] in ("pick", "place") and _node(st.get("target"), N) is None:
            fmt = f"unknown target {st.get('target')!r}; allowed: " + ", ".join(f"O{k}" for k in range(N))
        elif st["action"] == "place" and st.get("destination") != L:
            fmt = f"destination must be \"{L}\", got {st.get('destination')!r}"
        if fmt:
            return dict(base, fail_step=i, fail_kind="format", feedback=f"step {i + 1}: {fmt}")
    acts = [st["action"] for st in plan]
    if "infeasible" in acts:
        if acts != ["infeasible"]:
            return dict(base, fail_step=acts.index("infeasible"), fail_kind="format",
                        feedback="infeasible() must be the only action in the plan")
        return dict(base, infeasible_declared=True, fail_step=None, fail_kind="infeasible", feedback=None)
    idx = [i for i, a in enumerate(acts) if a == "done"]
    if not idx:
        return dict(base, fail_step=len(plan), fail_kind="no_done", feedback="the plan does not end with done()")
    if idx != [len(plan) - 1]:
        return dict(base, fail_step=idx[0], fail_kind="done_position",
                    feedback=f"step {idx[0] + 1}: done() must appear exactly once, as the last step")
    parts = []
    for i, st in enumerate(plan[:-1]):
        a, x = st["action"], _node(st["target"], N)
        new, err = step(state, a, x, oracle)
        if err:
            why, kind = err
            parts.append(f"{_str(st, N)}(Failed because {why})" if why else f"{_str(st, N)}(Failed)")
            parts += [f"{_str(s2, N)}(Not executed)" for s2 in plan[i + 1:]]
            return dict(base, fail_step=i, fail_kind=kind or "symbolic", feedback=", ".join(parts))
        parts.append(f"{_str(st, N)}(Success)")
        state = new
    parts.append("done()(Success)")
    if state[0] != target:
        return dict(base, n_high=len(plan) - 1, fail_step=len(plan) - 1, fail_kind="not_hold_target",
                    feedback=", ".join(parts) + f"(Task: O{target} is not held in the gripper)")
    return dict(base, feasible=True, n_high=len(plan) - 1, fail_step=None, fail_kind=None, feedback=None)


if __name__ == "__main__":
    # 自我測試（需 MoveIt）：四種改寫各一案 + g6 的其餘案例；斷言回饋不含 "violates"
    REPO = Path(__file__).resolve().parents[1]
    P = lambda x: {"action": "pick", "target": f"O{x}"}
    Q = lambda x: {"action": "place", "target": f"O{x}", "destination": "table"}
    D = {"action": "done"}
    proc = OracleProc()
    try:
        cases = [("stkb3_scene0001", [P(0), D], 0, False, "pick(O0)(Failed because O1 is ontop_of O0), done()(Not executed)"),
                 ("stkb3_scene0001", [P(1), P(0), D], 0, False, "pick(O0)(Failed because the gripper holds O1)"),
                 ("stkb3_scene0001", [Q(1), D], 1, False, "place(O1, table)(Failed because the gripper holds nothing)"),
                 ("stkb3_scene0001", [P(2), Q(1), D], 1, False, "place(O1, table)(Failed because the gripper holds O2)"),
                 ("stkb3_scene0001", [P(1), Q(1), P(0), D], 0, True, None),
                 ("stkb3_scene0001", [P(2), Q(2), D], 2, False, "(Task: O2 is not held in the gripper)"),
                 ("stkb3_scene0001", [{"action": "infeasible"}], 0, False, None),
                 ("stkb3_scene0003", [P(2), D], 2, False, "pick(O2)(Failed), done()(Not executed)")]
        for sc, plan, tgt, exp, kw in cases:
            sg, s0 = load_sg(REPO / "data" / "eval" / "llm_label_sg_perview" / sc / "scene_graph.json")
            r = check(plan, sg, s0, tgt, Oracle(proc, sc))
            ok = r["feasible"] == exp and (kw is None or kw in (r["feedback"] or "")) and "violates" not in (r["feedback"] or "")
            print("OK " if ok else "BAD", sc[-4:], json.dumps(plan), r["feasible"], r["fail_kind"], r["feedback"])
            assert ok
    finally:
        proc.close()
