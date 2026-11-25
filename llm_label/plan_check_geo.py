#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_geo.py — 符號檢查 + 按需幾何驗證（pick 時才呼叫 MoveIt grasp oracle）+ BFS 最短計畫

使用者 2026-10-22 確認（規格二修訂版：按需驗證）：
  動作集 {pick(X), place(X, "table"), done()}；不帶視角。
  狀態 = (hold, on, present)；初始 hold=None、on=scene_graph on、present=全部物體。
  pick(X)：① 符號：手空（gripper_empty）、clear(X)（無 Z 使 on(Z,X)）——不呼叫 MoveIt；
            ② X 必須在場（已被 place 的物體不在 MoveIt 場景，規格限制 → 不支援再次拿起，回饋說明）；
            ③ 幾何：grasp oracle（llm_label/exec/grasp_oracle.py，grasp_gen_v3 規則，場景 = present）：
               可夾 → hold=X、刪 on(X,·)；被擋 → 回饋「O_z is in the way」；無候選且無擋 → 回饋「no collision-free grasp」。
  place(X, "table")：hold==X → hold=None、present −= {X}（放下的物體自場景移除＝假設放到不擋路處，規格限制）。
  done()：恰一次且在最後；done 時 hold == 目標。
  無解判定（規劃前、每題一次）：oracle(目標, present={目標})——只剩目標仍不可夾 → 回覆「無法完成規劃」。
  oracle 結果以 (X, present) 快取（每個 Oracle 物件＝每題獨立）。
回饋文字（英文，給 LLM）格式沿用 plan_check_prim / plan_check_sayplan（step i: <動作> fails: ...）。
純 Python；Oracle 以子行程啟動 grasp_oracle.py（webots_visual_hull 環境），呼叫端 shell 需已 source ROS2、設 ROS_DOMAIN_ID。
"""
import collections
import json
import re
import subprocess
from pathlib import Path

ACTIONS = ("pick", "place", "done")
L = "table"
ORACLE = Path(__file__).resolve().parent / "exec" / "grasp_oracle.py"


class OracleProc:
    """grasp_oracle.py 常駐子行程（整個執行期共用一個；快取在 Oracle 物件）。"""
    def __init__(self):
        self.p = subprocess.Popen([str(ORACLE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"grasp oracle 未就緒：{line!r}")

    def ask(self, scene, x, present):
        self.p.stdin.write(json.dumps(dict(scene=scene, target=x, present=sorted(present))) + "\n"); self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def close(self):
        self.p.stdin.close(); self.p.wait(timeout=30)


class Oracle:
    """一題（或一個範例）的 oracle 快取與呼叫紀錄。"""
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


def step(state, a, x, oracle):
    """回傳 (新狀態, None) 或 (None, 違反說明)。"""
    hold, on, present = state
    if a == "pick":
        if hold is not None:
            return None, f"violates gripper_empty because O{hold} is in the gripper"
        tops = sorted(z for z, y in on if y == x)
        if tops:
            return None, (f"violates clear(O{x}) because " + ", ".join(f"on(O{z},O{x})" for z in tops)
                          + "; " + ", ".join(f"pick O{z} and place it on the table" for z in tops) + " first")
        if x not in present:
            return None, f"O{x} was already placed on the table; picking a placed object again is not supported"
        r = oracle(x, present)
        if not r["graspable"]:
            if r["blockers"]:
                return None, ("the motion planner found no collision-free grasp; "
                              + ", ".join(f"O{z}" for z in r["blockers"]) + f" is in the way of O{x}")
            return None, f"the motion planner found no collision-free grasp for O{x} from the robot's position"
        return (x, frozenset(t for t in on if t[0] != x), present), None
    if a == "place":
        if hold != x:
            return None, f"violates in_gripper(O{x})" + (" because the gripper is empty" if hold is None
                                                       else f" because O{hold} is in the gripper")
        return (None, on, present - {x}), None
    raise ValueError(a)


def check(plan, sg, state, target, oracle):
    """plan：LLM 解析出的 list（或 None）。回傳 dict(feasible, n_high, fail_step, feedback)。"""
    N = len(sg["nodes"])
    if not isinstance(plan, list) or not plan:
        return dict(feasible=False, n_high=None, fail_step=None, feedback='output has no non-empty JSON list under key "plan"')
    for i, st in enumerate(plan):
        fmt = None
        if not isinstance(st, dict):
            fmt = "step is not a JSON object"
        elif st.get("action") not in ACTIONS:
            fmt = f"action {st.get('action')!r} is not allowed; allowed actions: {', '.join(ACTIONS)}"
        elif st["action"] != "done" and _node(st.get("target"), N) is None:
            fmt = f"unknown target {st.get('target')!r}; allowed: " + ", ".join(f"O{k}" for k in range(N))
        elif st["action"] == "place" and st.get("destination") != L:
            fmt = f"destination must be \"{L}\", got {st.get('destination')!r}"
        if fmt:
            return dict(feasible=False, n_high=None, fail_step=i, feedback=f"step {i + 1}: {fmt}")
    idx = [i for i, st in enumerate(plan) if st["action"] == "done"]
    if not idx:
        return dict(feasible=False, n_high=None, fail_step=len(plan), feedback="the plan does not end with done()")
    if idx != [len(plan) - 1]:
        return dict(feasible=False, n_high=None, fail_step=idx[0],
                    feedback=f"step {idx[0] + 1}: done() must appear exactly once, as the last step")
    for i, st in enumerate(plan[:-1]):
        a, x = st["action"], _node(st["target"], N)
        desc = f"pick(O{x})" if a == "pick" else f"place(O{x}, {L})"
        new, err = step(state, a, x, oracle)
        if err:
            return dict(feasible=False, n_high=None, fail_step=i, feedback=f"step {i + 1}: {desc} fails: {err}")
        state = new
    if state[0] != target:
        held = f"it holds O{state[0]}" if state[0] is not None else "it is empty"
        return dict(feasible=False, n_high=len(plan) - 1, fail_step=len(plan) - 1,
                    feedback=f"step {len(plan)}: done() is called but the gripper does not hold the target O{target} ({held})")
    return dict(feasible=True, n_high=len(plan) - 1, fail_step=None, feedback=None)


def unsolvable(target, oracle):
    """只剩目標在場仍不可夾 → True（無法完成規劃）。"""
    return not oracle(target, {target})["graspable"]


def optimal_plan(sg, state, target, oracle, max_depth=8):
    """BFS 最短計畫（list of step dict，結尾 done）；找不到回 None。"""
    N = len(sg["nodes"])
    acts = [("pick", x) for x in range(N)] + [("place", x) for x in range(N)]
    seen, q = {state}, collections.deque([(state, [])])
    while q:
        s, path = q.popleft()
        if s[0] == target:
            return [dict(action="pick", target=f"O{x}") if a == "pick" else dict(action="place", target=f"O{x}", destination=L)
                    for a, x in path] + [dict(action="done")]
        if len(path) >= max_depth:
            continue
        for a, x in acts:
            t, _ = step(s, a, x, oracle)
            if t is not None and t not in seen:
                seen.add(t); q.append((t, path + [(a, x)]))
    return None


if __name__ == "__main__":
    # 自我測試（需 MoveIt）：stkb3_scene0001（O1 sugar_box on O0 pudding_box）
    import sys
    REPO = Path(__file__).resolve().parents[1]
    sc = sys.argv[1] if len(sys.argv) > 1 else "stkb3_scene0001"
    sg, s0 = load_sg(REPO / "data" / "eval" / "llm_label_sg_perview" / sc / "scene_graph.json")
    P = lambda x: {"action": "pick", "target": f"O{x}"}
    Q = lambda x: {"action": "place", "target": f"O{x}", "destination": "table"}
    D = {"action": "done"}
    proc = OracleProc()
    try:
        cases = [([P(0), D], 0, False, "clear"), ([P(1), Q(1), P(0), D], 0, None, None), ([P(2), D], 2, None, None),
                 ([P(2)], 2, False, "does not end with done"), ([P(2), Q(2), D], 2, False, "does not hold"),
                 ([P(1), P(0), D], 0, False, "gripper_empty"), ([Q(2), D], 2, False, "in_gripper"),
                 ([{"action": "remove", "target": "O1"}, D], 1, False, "not allowed"), (None, 0, False, "JSON")]
        for plan, tgt, exp, kw in cases:
            orc = Oracle(proc, sc)
            r = check(plan, sg, s0, tgt, orc)
            ok = (exp is None or r["feasible"] == exp) and (kw is None or kw in r["feedback"])
            print("OK " if ok else "BAD", tgt, json.dumps(plan), r["feasible"], r["feedback"], f"oracle 呼叫 {len(orc.log)}")
            assert ok
        for t in range(len(sg["nodes"])):
            orc = Oracle(proc, sc)
            print(f"O{t} 無解={unsolvable(t, orc)} 最短={optimal_plan(sg, s0, t, orc)} oracle 呼叫 {len(orc.log)}、"
                  f"MoveIt 檢查 {orc.n_checks()}")
    finally:
        proc.close()
