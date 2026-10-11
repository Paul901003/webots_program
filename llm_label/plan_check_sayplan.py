#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_sayplan.py — 在 plan_check_prim 之上加 SayPlan 式 done()：計畫必須以 done 結尾，done 時須滿足任務成功條件

依據：SayPlan（Rana et al., CoRL 2023, arXiv 2307.06135v2）附錄 J：Environment Functions 含
  `done(): Call when the task is completed.`，附錄 K/L 範例計畫皆以 done 結尾。
規則（使用者 2026-10-12 同意的規格）：
  動作集 {pick, place, done}；pick/place 的展開與前置條件完全沿用 plan_check_prim（不改）。
  done 必須恰好出現一次且在最後一步；done 的前置條件 = 拿起任務成功條件（hold=目標 且 ee=above(目標)）。
  done 不展開成基本動作（不計入 n_prim）；n_high 不含 done。
另提供 optimal_plan：同規則 BFS 回傳一條最短高階計畫（含結尾 done），供產生 prompt 範例（不手寫）。
"""
import collections

import plan_check_prim as PC

ACTIONS = ("pick", "place", "done")


def check(plan, sg, state, target):
    if not isinstance(plan, list) or not plan:
        return dict(feasible=False, n_high=None, n_prim=None, fail_step=None, prims=None,
                    feedback='output has no non-empty JSON list under key "plan"')
    for i, st in enumerate(plan):
        if isinstance(st, dict) and st.get("action") not in ACTIONS:
            return dict(feasible=False, n_high=None, n_prim=None, fail_step=i, prims=None,
                        feedback=f"step {i + 1}: action {st.get('action')!r} is not allowed; "
                                 f"allowed actions: {', '.join(ACTIONS)}")
    idx = [i for i, st in enumerate(plan) if isinstance(st, dict) and st.get("action") == "done"]
    if not idx:
        return dict(feasible=False, n_high=None, n_prim=None, fail_step=len(plan), prims=None,
                    feedback="the plan does not end with done()")
    if idx != [len(plan) - 1]:
        return dict(feasible=False, n_high=None, n_prim=None, fail_step=idx[0], prims=None,
                    feedback=f"step {idx[0] + 1}: done() must appear exactly once, as the last step")
    body = plan[:-1]
    if not body:
        return dict(feasible=False, n_high=0, n_prim=0, fail_step=len(plan) - 1, prims=[],
                    feedback=f"step 1: done() is called but the gripper does not hold the target O{target} "
                             "lifted above it (it is empty)")
    r = PC.check(body, sg, state, target)
    if r["feedback"] and r["feedback"].startswith("after the last step"):
        r["feedback"] = f"step {len(plan)}: done() is called but" + r["feedback"][len("after the last step"):]
    return r


def optimal_plan(sg, state, target, max_depth=8):
    """BFS 最短高階計畫（list of step dict，結尾 done）。視角依 sg['views'] 順序取第一個可行者。"""
    N, views = len(sg["nodes"]), sg["views"]
    acts = [("pick", x, v) for x in range(N) for v in views] + [("place", x, None) for x in range(N)]
    seen, q = {state}, collections.deque([(state, [])])
    while q:
        s, path = q.popleft()
        if s[2] == target and s[0] == ("above", target):
            steps = [dict(action="pick", target=f"O{x}", view=v) if a == "pick"
                     else dict(action="place", target=f"O{x}", destination="table") for a, x, v in path]
            return steps + [dict(action="done")]
        if len(path) >= max_depth:
            continue
        for a, x, v in acts:
            t, _, _ = PC.run_high(s, a, x, v, sg)
            if t is not None and t not in seen:
                seen.add(t); q.append((t, path + [(a, x, v)]))
    raise ValueError(f"target O{target} 在 {max_depth} 高階步內不可達")


if __name__ == "__main__":
    import sys
    sg, s0 = PC.load_sg(sys.argv[1] if len(sys.argv) > 1 else
                        "data/eval/llm_label_sg_perview/stkb3_scene0001/scene_graph.json")
    v = sg["views"][0]
    P = lambda x: {"action": "pick", "target": f"O{x}", "view": v}
    Q = lambda x: {"action": "place", "target": f"O{x}", "destination": "table"}
    D = {"action": "done"}
    cases = [
        ([P(2), D], 2, True, None),
        ([P(2)], 2, False, "does not end with done"),
        ([P(2), D, Q(2)], 2, False, "exactly once"),
        ([P(2), Q(2), D], 2, False, "done() is called but"),
        ([D], 2, False, "done() is called but"),
        ([P(1), Q(1), P(0), D], 0, True, None),
        ([P(0), D], 0, False, "clear"),
        ([{"action": "remove", "target": "O1"}, D], 1, False, "not allowed"),
    ]
    for plan, tgt, exp, kw in cases:
        r = check(plan, sg, s0, tgt)
        ok = r["feasible"] == exp and (kw is None or kw in r["feedback"])
        print("OK " if ok else "BAD", r["feasible"], r["feedback"])
        assert ok
    for t in range(len(sg["nodes"])):
        p = optimal_plan(sg, s0, t)
        assert check(p, sg, s0, t)["feasible"]
        print("optimal", t, p)
