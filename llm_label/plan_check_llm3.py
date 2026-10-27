#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_llm3.py — 檢查器：符號檢查同 plan_check_geo；pick 的幾何檢查用 grasp_oracle_llm3（LLM³ 式關卡）；
回饋改為 LLM³ 式「每個動作附結果」（AssassinWS/LLM-TAMP planners/llm_tamp_planner.py：f"{action}(Motion: {feedback})" 逗號串接）。

使用者 2026-10-27 確認（g5 規格）：
  動作集 {pick(X), place(X, "table"), done(), infeasible()}。infeasible 必須是計畫中唯一的動作（LLM 回答無法完成 → 該題記失敗）。
  逐步執行，每步寫成 <動作>(<結果>)，逗號串接；第一個失敗之後的動作寫 (Not executed)。
    成功 → (Success)
    符號失敗 → (Failed because <同 plan_check_geo 的原因文字>)
    pick 幾何失敗 → 只回饋 LLM 可藉搬動其他物體修正的兩類（LLM³ 原文句型）：
       終點姿態碰到目標以外、非支撐物、非桌面的物體 → "the end configuration is in collision with object O_a, O_b"
       有 no_path 紀錄 → "no collision-free trajectory is found"
       兩類都有 → 以 "; " 串接；兩類都沒有（只有 too_wide / no_grasp_height / no_ik / collision_target / 桌面 / 自碰撞）→ (Failed)
       （全部類別皆記錄於 oracle 紀錄，作失敗歸因用，不回饋）
    done 之前全部成功但手上不是目標 → done()(Success) 後加 (Task: O_t is not held in the gripper)（LLM³ 的 Task 回饋）
  place 後物體自 MoveIt 場景移除（同 plan_check_geo 的限制）。oracle 結果以 (X, present) 快取，每題獨立。
"""
import json
import re
import subprocess
from pathlib import Path

ACTIONS = ("pick", "place", "done", "infeasible")
L = "table"
ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle_llm3.py"


class OracleProc:
    def __init__(self):
        self.p = subprocess.Popen([str(ORACLE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"grasp oracle (llm3) 未就緒：{line!r}")

    def ask(self, scene, x, present):
        self.p.stdin.write(json.dumps(dict(scene=scene, target=x, present=sorted(present))) + "\n"); self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def close(self):
        self.p.stdin.close(); self.p.wait(timeout=60)


class Oracle:
    def __init__(self, proc, scene):
        self.proc, self.scene, self.cache, self.log = proc, scene, {}, []

    def __call__(self, x, present):
        key = (x, frozenset(present))
        if key not in self.cache:
            r = self.proc.ask(self.scene, x, present)
            self.cache[key] = r
            self.log.append(dict(target=x, present=sorted(present), **r))
        return self.cache[key]

    def n_checks(self):
        return sum(r["n_checks"] for r in self.log)


def load_sg(path):
    sg = json.loads(open(path).read())
    N = len(sg["nodes"])
    on = frozenset((a, b) for a in range(N) for b in range(N) if sg["on"][a][b])
    return sg, (None, on, frozenset(range(N)))


def _node(s, N):
    m = re.fullmatch(r"O(\d+)", s) if isinstance(s, str) else None
    return int(m.group(1)) if m and int(m.group(1)) < N else None


def geo_feedback(r, supports):
    """oracle 失敗回傳 → 回饋文字（None ＝ 只寫 (Failed)）。"""
    s = r["summary"]
    sup = {f"O{z}" for z in supports}
    objs = sorted((o for o in s["collision_objs"] if o.startswith("O") and o not in sup), key=lambda o: int(o[1:]))
    parts = []
    if objs:
        parts.append("the end configuration is in collision with object " + ", ".join(objs))
    if any(k.startswith("no_path") for k in s["attempt_gates"]):
        parts.append("no collision-free trajectory is found")
    return "; ".join(parts) if parts else None


def step(state, a, x, oracle):
    """回傳 (新狀態, None) 或 (None, (原因文字或 None, 紀錄))。"""
    hold, on, present = state
    if a == "pick":
        if hold is not None:
            return None, (f"violates gripper_empty because O{hold} is in the gripper", None)
        tops = sorted(z for z, y in on if y == x)
        if tops:
            return None, ((f"violates clear(O{x}) because " + ", ".join(f"on(O{z},O{x})" for z in tops)
                           + "; " + ", ".join(f"pick O{z} and place it on the table first" for z in tops)), None)
        if x not in present:
            return None, (f"O{x} was already placed on the table; picking a placed object again is not supported", None)
        r = oracle(x, present)
        if not r["graspable"]:
            return None, (geo_feedback(r, r["supports"]), "geo")
        return (x, frozenset(t for t in on if t[0] != x), present), None
    if a == "place":
        if hold != x:
            return None, ((f"violates in_gripper(O{x})" + (" because the gripper is empty" if hold is None
                                                          else f" because O{hold} is in the gripper")), None)
        return (None, on, present - {x}), None
    raise ValueError(a)


def _str(st, N):
    a = st["action"]
    if a == "pick":
        return f"pick({st['target']})"
    if a == "place":
        return f"place({st['target']}, {L})"
    return f"{a}()"


def check(plan, sg, state, target, oracle):
    """回傳 dict(feasible, infeasible_declared, n_high, fail_step, fail_kind, feedback)。"""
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
    # 自我測試（需 MoveIt）：stkb3_scene0001（O1 on O0）與 stkb3_scene0003 O2（水壺，太寬）
    import sys
    REPO = Path(__file__).resolve().parents[1]
    P = lambda x: {"action": "pick", "target": f"O{x}"}
    Q = lambda x: {"action": "place", "target": f"O{x}", "destination": "table"}
    D = {"action": "done"}
    proc = OracleProc()
    try:
        cases = [("stkb3_scene0001", [P(0), D], 0, False, "pick(O0)(Failed because violates clear(O0)"),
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
    finally:
        proc.close()
