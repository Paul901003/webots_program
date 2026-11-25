#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g6.py — g6 檢查器：同 plan_check_llm3（g5），唯一差異：clear 違規的回饋不附解法提示。

使用者 2026-10-27 確認（選項 A）：
  g5：pick(O0)(Failed because violates clear(O0) because on(O1,O0); pick O1 and place it on the table first)
  g6：pick(O0)(Failed because violates clear(O0) because on(O1,O0))
  提示句來源：plan/plan_check_schema.md §4 的範例（「請先 remove(B)」），只設想「抓的就是目標」；
  LLM 抓錯物體（目標在上、抓下面的支撐物）時，提示叫 LLM 把目標放到桌上。SayPlan、LLM³ 的回饋皆不附解法。
其餘（動作集、格式檢查、gripper_empty / in_gripper 回饋句、幾何檢查與回饋篩選、Task 回饋）全部同 plan_check_llm3（import 沿用，不改舊檔）。
"""
import json
from pathlib import Path

import plan_check_llm3 as PC

OracleProc, Oracle, load_sg, ACTIONS, L = PC.OracleProc, PC.Oracle, PC.load_sg, PC.ACTIONS, PC.L
_node, _str = PC._node, PC._str


def step(state, a, x, oracle):
    """同 PC.step，只有 clear 違規的原因文字不附解法。"""
    hold, on, present = state
    if a == "pick" and hold is None:
        tops = sorted(z for z, y in on if y == x)
        if tops:
            return None, (f"violates clear(O{x}) because " + ", ".join(f"on(O{z},O{x})" for z in tops), None)
    return PC.step(state, a, x, oracle)


def check(plan, sg, state, target, oracle):
    """同 PC.check（逐行相同），只把 step 換成本檔的 step。"""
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
    # 自我測試（需 MoveIt）：g5 的 8 案（第 1 案預期字串改新句）+ 1 案斷言 clear 回饋無「first」
    REPO = Path(__file__).resolve().parents[1]
    P = lambda x: {"action": "pick", "target": f"O{x}"}
    Q = lambda x: {"action": "place", "target": f"O{x}", "destination": "table"}
    D = {"action": "done"}
    proc = OracleProc()
    try:
        cases = [("stkb3_scene0001", [P(0), D], 0, False, "pick(O0)(Failed because violates clear(O0) because on(O1,O0)), done()(Not executed)"),
                 ("stkb3_scene0001", [P(1), Q(1), P(0), D], 0, True, None),
                 ("stkb3_scene0001", [P(2), D], 2, True, None),
                 ("stkb3_scene0001", [P(2), Q(2), D], 2, False, "(Task: O2 is not held in the gripper)"),
                 ("stkb3_scene0001", [P(1), P(0), D], 0, False, "violates gripper_empty"),
                 ("stkb3_scene0001", [{"action": "infeasible"}], 0, False, None),
                 ("stkb3_scene0001", [{"action": "infeasible"}, D], 0, False, "must be the only action"),
                 ("stkb3_scene0003", [P(2), D], 2, False, "pick(O2)(Failed), done()(Not executed)")]
        for sc, plan, tgt, exp, kw in cases:
            sg, s0 = load_sg(REPO / "data" / "eval" / "llm_label_sg_perview" / sc / "scene_graph.json")
            r = check(plan, sg, s0, tgt, Oracle(proc, sc))
            ok = r["feasible"] == exp and (kw is None or kw in (r["feedback"] or ""))
            print("OK " if ok else "BAD", sc[-4:], json.dumps(plan), r["feasible"], r["infeasible_declared"], r["fail_kind"], r["feedback"])
            assert ok
        sg, s0 = load_sg(REPO / "data" / "eval" / "llm_label_sg_perview" / "stkb3_scene0001" / "scene_graph.json")
        r = check([P(0), Q(0), P(1), D], sg, s0, 1, Oracle(proc, "stkb3_scene0001"))
        ok = r["fail_kind"] == "symbolic" and "first" not in r["feedback"] and "on(O1,O0)" in r["feedback"]
        print("OK " if ok else "BAD", "0001 抓錯支撐物", r["feedback"])
        assert ok
    finally:
        proc.close()
