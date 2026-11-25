#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g11.py — g11 檢查器（使用者 2026-10-28 依論文決定的 6 項，見 plan_llava_g11.py）。

動作集 {pick(X), place(X, "table"), done()}（拿掉 infeasible：SayPlan、LLM³ 皆無；出現即格式錯誤）。
狀態 = (hold, on, moved)；moved：已被放下的物體 → 世界座標總平移 [dx,dy,dz]。所有物體始終在場（可再拿起）。
pick(X)：
  ① 手上有 H（含 H == X）→ 先自動放下 H（照 LLM³ pb_env.pick：attachments 非空先 release_gripper）：
     oracle spot(H) 找桌面空位 → moved[H] 更新、hold=None；找不到空位 → pick(X)(Failed because no free spot on the table)。
     回饋只報 pick(X) 本身（同 LLM³）。
  ② clear：O_z 壓在 X 上 → (Failed because O_z is ontop_of X)（g10 用語）。
  ③ 幾何：oracle grasp(X, on, moved)；不可夾 → geo_feedback（下）。可夾 → hold=X、刪 on(X,·)。
place(X)：hold != X → g10 用語（the gripper holds nothing / the gripper holds O_h）；
  否則 spot(X) → moved[X] 更新、hold=None；找不到 → (Failed because no free spot on the table)（自訂）。place 的手臂運動不檢查（限制）。
done()：恰一次且在最後；手上不是目標 → (Task: O_t is not held in the gripper)。
geo_feedback（目標全部候選失敗時，依序、去重、"; " 串接）：
  no_ik 候選 → "no IK solution exists for the grasping pose"（LLM³ pb_env.py:408 原句）
  夾取姿態碰到目標以外、非支撐物、非桌面/手臂的物體 → "the end configuration is in collision with object O_a, O_b"（LLM³）
  任一 no_path → "no collision-free trajectory is found"（LLM³）
  too_wide → "the object is wider than the gripper opening"（自訂）
  no_grasp_height_table → "no grasp height keeps the fingers above the table"（自訂）
  no_grasp_height_support → "no grasp height keeps the fingers above the supporting object"（自訂）
  其餘（只碰目標本身 collision_target、只碰桌面/支撐物/手臂、no_grasp_width）不回饋；全無可回饋者 → (Failed)。
"""
import json
import re
import subprocess
from pathlib import Path

ACTIONS = ("pick", "place", "done")
L = "table"
ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle_g11.py"
NO_SPOT = "no free spot on the table"


class OracleProc:
    def __init__(self, oracle_path=ORACLE):
        """oracle_path：預設 exec/grasp_oracle_g11.py（g12 傳 grasp_oracle_g12.py）。"""
        self.p = subprocess.Popen([str(oracle_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"grasp oracle (g11) 未就緒：{line!r}")

    def ask(self, **req):
        self.p.stdin.write(json.dumps(req) + "\n"); self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def close(self):
        self.p.stdin.close(); self.p.wait(timeout=60)


class Oracle:
    def __init__(self, proc, scene, N):
        self.proc, self.scene, self.N, self.cache, self.log = proc, scene, N, {}, []

    def __call__(self, cmd, x, on, moved):
        key = (cmd, x, on, moved)
        if key not in self.cache:
            req = dict(cmd=cmd, scene=self.scene, target=x, present=list(range(self.N)),
                       moved={str(k): v for k, v in moved}, on=sorted([list(t) for t in on]))
            r = self.proc.ask(**req)
            self.cache[key] = r
            self.log.append(dict(cmd=cmd, target=x, on=req["on"], moved=req["moved"], **r))
        return self.cache[key]

    def n_checks(self):
        return sum(r.get("n_checks", 0) for r in self.log)


def load_sg(path):
    sg = json.loads(open(path).read())
    N = len(sg["nodes"])
    on = frozenset((a, b) for a in range(N) for b in range(N) if sg["on"][a][b])
    return sg, (None, on, ())


def _node(s, N):
    m = re.fullmatch(r"O(\d+)", s) if isinstance(s, str) else None
    return int(m.group(1)) if m and int(m.group(1)) < N else None


def geo_feedback(r):
    s = r["summary"]; co, ag = s["cand_outcomes"], s["attempt_gates"]
    sup = {f"O{z}" for z in r["supports"]}
    objs = sorted((o for o in s["collision_objs"] if o.startswith("O") and o not in sup), key=lambda o: int(o[1:]))
    parts = []
    if co.get("no_ik"):
        parts.append("no IK solution exists for the grasping pose")
    if objs:
        parts.append("the end configuration is in collision with object " + ", ".join(objs))
    if any(k.startswith("no_path") for k in ag):
        parts.append("no collision-free trajectory is found")
    if co.get("too_wide"):
        parts.append("the object is wider than the gripper opening")
    if co.get("no_grasp_height_table"):
        parts.append("no grasp height keeps the fingers above the table")
    if co.get("no_grasp_height_support"):
        parts.append("no grasp height keeps the fingers above the supporting object")
    return "; ".join(parts) if parts else None


def _set(moved, x, v):
    return tuple(sorted({**dict(moved), x: tuple(v)}.items()))


def step(state, a, x, oracle):
    """回傳 (新狀態, None) 或 (None, (原因文字或 None, kind))。"""
    hold, on, moved = state
    if a == "pick":
        if hold is not None:
            sp = oracle("spot", hold, on, moved)
            if not sp["ok"]:
                return None, (NO_SPOT, "no_spot")
            moved, hold = _set(moved, hold, sp["new_moved"]), None
        tops = sorted(z for z, y in on if y == x)
        if tops:
            return None, (", ".join(f"O{z} is ontop_of O{x}" for z in tops), None)
        r = oracle("grasp", x, on, moved)
        if not r["graspable"]:
            return None, (geo_feedback(r), "geo")
        return (x, frozenset(t for t in on if t[0] != x), moved), None
    if a == "place":
        if hold != x:
            return None, ("the gripper holds nothing" if hold is None else f"the gripper holds O{hold}", None)
        sp = oracle("spot", x, on, moved)
        if not sp["ok"]:
            return None, (NO_SPOT, "no_spot")
        return (None, on, _set(moved, x, sp["new_moved"])), None
    raise ValueError(a)


def _str(st):
    a = st["action"]
    if a == "pick":
        return f"pick({st['target']})"
    if a == "place":
        return f"place({st['target']}, {L})"
    return f"{a}()"


def check(plan, sg, state, target, oracle):
    """回傳 dict(feasible, n_high, fail_step, fail_kind, feedback)。"""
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
            parts.append(f"{_str(st)}(Failed because {why})" if why else f"{_str(st)}(Failed)")
            parts += [f"{_str(s2)}(Not executed)" for s2 in plan[i + 1:]]
            return dict(base, fail_step=i, fail_kind=kind or "symbolic", feedback=", ".join(parts))
        parts.append(f"{_str(st)}(Success)")
        state = new
    parts.append("done()(Success)")
    if state[0] != target:
        return dict(base, n_high=len(plan) - 1, fail_step=len(plan) - 1, fail_kind="not_hold_target",
                    feedback=", ".join(parts) + f"(Task: O{target} is not held in the gripper)")
    return dict(base, feasible=True, n_high=len(plan) - 1, fail_step=None, fail_kind=None, feedback=None)


if __name__ == "__main__":
    # 自我測試（需 MoveIt）
    REPO = Path(__file__).resolve().parents[1]
    P = lambda x: {"action": "pick", "target": f"O{x}"}
    Q = lambda x: {"action": "place", "target": f"O{x}", "destination": "table"}
    D = {"action": "done"}
    proc = OracleProc()
    try:
        cases = [  # (場景, 計畫, 目標, 預期可行, 回饋需含, 回饋不可含)
            ("stkb3_scene0001", [P(0), D], 0, False, "pick(O0)(Failed because O1 is ontop_of O0), done()(Not executed)", None),
            ("stkb3_scene0001", [P(1), Q(1), P(0), D], 0, True, None, None),
            ("stkb3_scene0001", [P(1), P(0), D], 0, True, None, None),                       # 自動放下 O1 再拿 O0
            ("stkb3_scene0001", [P(1), Q(1), P(1), D], 1, True, None, None),                 # 放下的物體再拿起
            ("stkb3_scene0001", [Q(1), D], 1, False, "place(O1, table)(Failed because the gripper holds nothing)", None),
            ("stkb3_scene0001", [P(2), Q(1), D], 1, False, "place(O1, table)(Failed because the gripper holds O2)", None),
            ("stkb3_scene0001", [P(2), Q(2), D], 2, False, "(Task: O2 is not held in the gripper)", None),
            ("stkb3_scene0001", [{"action": "infeasible"}], 0, False, "action 'infeasible' is not allowed", None),
            ("stkb3_scene0003", [P(2), D], 2, False, "the object is wider than the gripper opening", "violates"),
            ("stkb4_scene0201", [P(1), D], 1, False, "no IK solution exists for the grasping pose", None),
        ]
        for sc, plan, tgt, exp, kw, bad in cases:
            sg, s0 = load_sg(REPO / "data" / "eval" / "llm_label_sg_perview" / sc / "scene_graph.json")
            orc = Oracle(proc, sc, len(sg["nodes"]))
            r = check(plan, sg, s0, tgt, orc)
            fb = r["feedback"] or ""
            ok = r["feasible"] == exp and (kw is None or kw in fb) and (bad is None or bad not in fb)
            spots = [(o["target"], o.get("shift_xy"), round(o["dist"], 3) if o.get("dist") is not None else None)
                     for o in orc.log if o["cmd"] == "spot"]
            print("OK " if ok else "BAD", sc[-4:], json.dumps(plan), r["feasible"], r["fail_kind"], fb, "spots:", spots)
            assert ok
        # 放下的物體再拿起時，幾何檢查用新位置：比較 O1 原位與放下後的 grasp 請求 moved
        sg, s0 = load_sg(REPO / "data" / "eval" / "llm_label_sg_perview" / "stkb3_scene0001" / "scene_graph.json")
        orc = Oracle(proc, "stkb3_scene0001", len(sg["nodes"]))
        check([P(1), Q(1), P(1), D], sg, s0, 1, orc)
        g = [o for o in orc.log if o["cmd"] == "grasp" and o["target"] == 1]
        assert len(g) == 2 and g[0]["moved"] == {} and "1" in g[1]["moved"], g
        print("OK  再拿起的 grasp 請求帶新位置：", g[1]["moved"])
    finally:
        proc.close()
