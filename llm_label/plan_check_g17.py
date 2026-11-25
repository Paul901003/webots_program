#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g17.py — g17（T2：Put A on B）檢查器（使用者 2026-11-08 確認 g17 規格；plan_check_g11.py 不改）。

動作 {pick(X), place(X, D), done()}；D＝"table" 或物體 ID（≠ X）。
狀態 = (hold, on, moved, q, grip)：q＝目前手臂姿態（每步從上一步結束的姿態出發）；grip＝夾取資訊（JSON 字串，place 用）。
pick(X)：
  ① 手上有 H → (Failed because the gripper holds O_h)（拿掉 g12 自動放下；照 PlanBench「hand empty 才能 pick」）。
  ② O_z 壓在 X 上 → (Failed because O_z is ontop_of X)（同 g12）。
  ③ oracle grasp（exec/grasp_oracle_g17.py；深度由深往淺、FK 指墊、原始網格、attach/detach、從 q 出發）；不可夾 → geo_feedback（同 g12 句子）。
place(X, D)：hold != X → the gripper holds nothing / the gripper holds O_h（同 g12）。
  D 是物體 j：O_z 壓在 j 上 → (Failed because O_z is ontop_of O_j)（同 pick 句型）。
  oracle place：不通過 → place_feedback：
    no_spot → "no free spot on the table"（同 g12）
    no_ik → "no IK solution exists for the placing pose"（LLM³ 句型，grasping→placing）
    放置姿態碰到物體 → "the placing pose is in collision with object O_a, O_b"（LLM³ 句型）
    任一 no_path → "no collision-free trajectory is found"（LLM³）
  通過 → moved[X] 更新、hold=None；D 是 j 時加 on(X, j)。
done()：恰一次且在最後；任務目標 (A ontop_of B) 不成立 → (Task: O_a is not ontop_of O_b)。
通過的計畫附 trajectory（每步的軌跡段，執行時照用、不重新規劃）。
"""
import json
import re
import subprocess
from pathlib import Path

import plan_check_g11 as PC                   # noqa: E402  （load_sg / _node / geo_feedback 沿用）

ACTIONS = ("pick", "place", "done")
L = "table"
ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle_g17.py"
NO_SPOT = PC.NO_SPOT


class OracleProc(PC.OracleProc):
    def __init__(self, oracle_path=ORACLE):
        super().__init__(oracle_path)


class Oracle:
    def __init__(self, proc, scene, N):
        self.proc, self.scene, self.N, self.cache, self.log = proc, scene, N, {}, []

    def __call__(self, cmd, x, on, moved, q, grip=None, dest=None):
        key = (cmd, x, on, moved, q, grip, dest)
        if key not in self.cache:
            req = dict(cmd=cmd, scene=self.scene, target=x, present=list(range(self.N)),
                       moved={str(k): v for k, v in moved}, on=sorted([list(t) for t in on]), q=list(q))
            if cmd == "place":
                req.update(grip=json.loads(grip), dest=dest)
            r = self.proc.ask(**req)
            self.cache[key] = r
            lg = {k: v for k, v in r.items() if k != "traj"}
            if isinstance(lg.get("chosen"), dict):
                lg["chosen"] = {k: v for k, v in lg["chosen"].items() if k != "traj"}
            self.log.append(dict(req, **lg))
        return self.cache[key]


def place_feedback(r):
    if r["gate"] == "no_spot":
        return NO_SPOT
    if r["gate"] == "no_ik":
        return "no IK solution exists for the placing pose"
    at = r.get("attempts", [])
    objs = sorted({o for a in at if a["gate"] == "collision" for o in a["objs"] if o.startswith("O")}, key=lambda o: int(o[1:]))
    parts = []
    if objs:
        parts.append("the placing pose is in collision with object " + ", ".join(objs))
    if any(a["gate"] == "no_path" for a in at):
        parts.append("no collision-free trajectory is found")
    return "; ".join(parts) if parts else None


def _set(moved, x, v):
    return tuple(sorted({**dict(moved), x: tuple(v)}.items()))


def _q(q):
    return tuple(round(float(v), 6) for v in q)


def step(state, st, oracle, N):
    """回傳 (新狀態, 軌跡段, None) 或 (None, None, (原因或 None, kind))。"""
    hold, on, moved, q, grip = state
    a, x = st["action"], PC._node(st["target"], N)
    if a == "pick":
        if hold is not None:
            return None, None, (f"the gripper holds O{hold}", None)
        tops = sorted(z for z, y in on if y == x)
        if tops:
            return None, None, (", ".join(f"O{z} is ontop_of O{x}" for z in tops), None)
        r = oracle("grasp", x, on, moved, q)
        if not r["graspable"]:
            return None, None, (PC.geo_feedback(r), "geo")
        ch = r["chosen"]
        g = json.dumps({k: ch[k] for k in ("grasp_point", "prep", "u", "k", "close_finger", "q_grasp")}, sort_keys=True)
        return (x, frozenset(t for t in on if t[0] != x), moved, _q(ch["q_end"]), g), ch["traj"], None
    if a == "place":
        if hold != x:
            return None, None, ("the gripper holds nothing" if hold is None else f"the gripper holds O{hold}", None)
        d = st["destination"]
        j = None if d == L else PC._node(d, N)
        if j is not None:
            tops = sorted(z for z, y in on if y == j)
            if tops:
                return None, None, (", ".join(f"O{z} is ontop_of O{j}" for z in tops), None)
        r = oracle("place", x, on, moved, q, grip, L if j is None else j)
        if not r["ok"]:
            return None, None, (place_feedback(r), "geo_place")
        on2 = on | {(x, j)} if j is not None else on
        return (None, frozenset(on2), _set(moved, x, r["new_moved"]), _q(r["q_end"]), None), r["traj"], None
    raise ValueError(a)


def _str(st):
    a = st["action"]
    if a == "pick":
        return f"pick({st['target']})"
    if a == "place":
        return f"place({st['target']}, {st['destination']})"
    return f"{a}()"


def check(plan, sg, state, goal, oracle):
    """goal = (a, b)：任務 (O_a ontop_of O_b)。state = (hold, on, moved, q, grip)。回傳 dict(feasible, ..., trajectory)。"""
    N = len(sg["nodes"])
    base = dict(feasible=False, n_high=None, trajectory=None)
    if not isinstance(plan, list) or not plan:
        return dict(base, fail_step=None, fail_kind="JSON", feedback='output has no non-empty JSON list under key "plan"')
    for i, st in enumerate(plan):
        fmt = None
        if not isinstance(st, dict):
            fmt = "step is not a JSON object"
        elif st.get("action") not in ACTIONS:
            fmt = f"action {st.get('action')!r} is not allowed; allowed actions: {', '.join(ACTIONS)}"
        elif st["action"] in ("pick", "place") and PC._node(st.get("target"), N) is None:
            fmt = f"unknown target {st.get('target')!r}; allowed: " + ", ".join(f"O{k}" for k in range(N))
        elif st["action"] == "place" and not (st.get("destination") == L or
                                              (PC._node(st.get("destination"), N) is not None and st.get("destination") != st["target"])):
            fmt = (f"destination must be \"{L}\" or an object ID other than the target, got {st.get('destination')!r}")
        if fmt:
            return dict(base, fail_step=i, fail_kind="format", feedback=f"step {i + 1}: {fmt}")
    acts = [st["action"] for st in plan]
    idx = [i for i, a in enumerate(acts) if a == "done"]
    if not idx:
        return dict(base, fail_step=len(plan), fail_kind="no_done", feedback="the plan does not end with done()")
    if idx != [len(plan) - 1]:
        return dict(base, fail_step=idx[0], fail_kind="done_position",
                    feedback=f"step {idx[0] + 1}: done() must appear exactly once, as the last step")
    parts, traj = [], []
    for i, st in enumerate(plan[:-1]):
        new, tr, err = step(state, st, oracle, N)
        if err:
            why, kind = err
            parts.append(f"{_str(st)}(Failed because {why})" if why else f"{_str(st)}(Failed)")
            parts += [f"{_str(s2)}(Not executed)" for s2 in plan[i + 1:]]
            return dict(base, fail_step=i, fail_kind=kind or "symbolic", feedback=", ".join(parts), trajectory=traj)
        parts.append(f"{_str(st)}(Success)")
        traj.append(dict(step=i, action=_str(st), segments=tr))
        state = new
    parts.append("done()(Success)")
    a, b = goal
    if (a, b) not in state[1]:
        return dict(base, n_high=len(plan) - 1, fail_step=len(plan) - 1, fail_kind="goal_not_reached", trajectory=traj,
                    feedback=", ".join(parts) + f"(Task: O{a} is not ontop_of O{b})")
    return dict(base, feasible=True, n_high=len(plan) - 1, fail_step=None, fail_kind=None, feedback=None, trajectory=traj)


def load(path, q0):
    sg, (hold, on, moved) = PC.load_sg(path)
    return sg, (hold, on, moved, _q(q0), None)
