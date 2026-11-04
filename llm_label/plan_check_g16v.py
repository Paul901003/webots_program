#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_check_g16v.py — g16v 檢查器：VeriGraph 式逐步執行（使用者 2026-11-04 確認）。

依據 VeriGraph（Ekpo et al., ICRA 2026）程式庫 verigraph/core/iterative_planner.py、scripts/eval_iterative_planning.py：
  一次給一批動作，逐步檢查；通過者真的套用到目前狀態，遇第一個違規即停；回傳 (executed_so_far 新增, failed_at_step, failure_reason, 目前狀態)。
動作（使用者 2026-11-04）：pick(obj)、place(obj, dest)，dest ∈ {table, 任一物體}。
  pick：前置＝沒有 (其他, on, obj)；MoveIt 抓取檢查（grasp_oracle_g12，與 g12 同）。手上有東西 → 先自動放到桌上空位（同 g12）。
        後置＝刪 (obj, on, X)、加 (obj, inside_hand)。
  place(obj, table)：前置＝(obj, inside_hand)；空位由 oracle spot 算（同 g12）。後置＝obj 在桌上。
  place(obj, B)：前置＝(obj, inside_hand)、B 存在且 ≠ obj、B 不在手上、B 上面沒有東西；**只做符號檢查**（使用者 2026-11-04 同意；
        放到物體上的幾何檢查未實作，限制）。後置＝加 (obj, on, B)；幾何上把 obj 自 MoveIt 場景移除（removed），之後抓取檢查不再含它（限制）。
失敗代碼（VeriGraph enum 寫法；幾何類由 oracle summary 對應，可能多個）：
  STILL_HAS_CHILDREN / NOT_HOLDING / DEST_HAS_CHILDREN / INVALID_DEST / UNKNOWN_OBJECT / UNSUPPORTED_ACTION / INVALID_NUMBER_OF_ARGUMENTS /
  NO_FREE_SPOT / GRASP_NO_IK / GRASP_IN_COLLISION / GRASP_NO_PATH / TOO_WIDE / NO_GRASP_HEIGHT_TABLE / NO_GRASP_HEIGHT_SUPPORT / GRASP_FAILED
"""
import re

COMMAND = re.compile(r"(\w+)\(([^)]*)\)")


def _obj(s, N):
    m = re.fullmatch(r"o(\d+)", (s or "").strip().lower())
    return int(m.group(1)) if m and int(m.group(1)) < N else None


def geo_codes(r, supports):
    s = r["summary"]; co, ag = s["cand_outcomes"], s["attempt_gates"]
    sup = {f"O{z}" for z in supports}
    objs = sorted((o for o in s["collision_objs"] if o.startswith("O") and o not in sup), key=lambda o: int(o[1:]))
    codes = []
    if co.get("no_ik"):
        codes.append("GRASP_NO_IK")
    if objs:
        codes.append("GRASP_IN_COLLISION(" + ", ".join(objs) + ")")
    if any(k.startswith("no_path") for k in ag):
        codes.append("GRASP_NO_PATH")
    if co.get("too_wide"):
        codes.append("TOO_WIDE")
    if co.get("no_grasp_height_table"):
        codes.append("NO_GRASP_HEIGHT_TABLE")
    if co.get("no_grasp_height_support"):
        codes.append("NO_GRASP_HEIGHT_SUPPORT")
    return codes or ["GRASP_FAILED"]


class State:
    def __init__(self, sg):
        self.N = len(sg["nodes"])
        self.hold = None
        self.on = {(a, b) for a in range(self.N) for b in range(self.N) if sg["on"][a][b]}
        self.moved = {}
        self.removed = set()

    def relations(self):
        out = []
        for i in range(self.N):
            if self.hold == i:
                out.append(f"(O{i}, inside_hand)")
                continue
            sup = [b for (a, b) in sorted(self.on) if a == i]
            out += [f"(O{i}, on, O{b})" for b in sup] if sup else [f"(O{i}, on, table)"]
        return out


class Checker:
    def __init__(self, proc, scene, sg):
        self.proc, self.scene, self.sg = proc, scene, sg
        self.st = State(sg)
        self.log = []

    def _ask(self, cmd, x):
        st = self.st
        present = [i for i in range(st.N) if i not in st.removed]
        req = dict(cmd=cmd, scene=self.scene, target=x, present=present,
                   moved={str(k): v for k, v in st.moved.items()}, on=sorted([list(t) for t in st.on]))
        r = self.proc.ask(**req)
        self.log.append(dict(req=req, **r))
        return r

    def _release_to_table(self, h):
        sp = self._ask("spot", h)
        if not sp["ok"]:
            return False
        self.st.moved[h] = sp["new_moved"]; self.st.hold = None
        return True

    def step(self, text):
        """回傳 None（成功，已套用）或失敗代碼字串。"""
        m = COMMAND.search(text or "")
        if not m:
            return "INVALID_NUMBER_OF_ARGUMENTS"
        act, args = m.group(1).lower(), [p.strip() for p in m.group(2).split(",")] if m.group(2).strip() else []
        st, N = self.st, self.st.N
        if act == "pick":
            if len(args) != 1:
                return "INVALID_NUMBER_OF_ARGUMENTS"
            x = _obj(args[0], N)
            if x is None:
                return "UNKNOWN_OBJECT"
            if any(b == x for (_, b) in st.on):
                return "STILL_HAS_CHILDREN"
            if st.hold is not None and st.hold != x and not self._release_to_table(st.hold):
                return "NO_FREE_SPOT"
            if st.hold == x:
                return None
            if x in st.removed:
                return "GRASP_FAILED"            # 符號放在物體上、已自幾何場景移除者，不支援再抓（限制）
            r = self._ask("grasp", x)
            if not r["graspable"]:
                return ";".join(geo_codes(r, r["supports"]))
            st.on = {t for t in st.on if t[0] != x}; st.hold = x
            return None
        if act == "place":
            if len(args) != 2:
                return "INVALID_NUMBER_OF_ARGUMENTS"
            x = _obj(args[0], N)
            if x is None:
                return "UNKNOWN_OBJECT"
            if st.hold != x:
                return "NOT_HOLDING"
            d = args[1].strip().lower()
            if d == "table":
                return None if self._release_to_table(x) else "NO_FREE_SPOT"
            b = _obj(d, N)
            if b is None:
                return "UNKNOWN_OBJECT"
            if b == x:
                return "INVALID_DEST"
            if any(t[1] == b for t in st.on):
                return "DEST_HAS_CHILDREN"
            st.on.add((x, b)); st.hold = None; st.removed.add(x)
            return None
        return "UNSUPPORTED_ACTION"

    def execute(self, steps):
        """照 VeriGraph execute_steps：依序執行，遇第一個失敗即停。回傳 (newly_executed, failed_at_step, failure_reason)。"""
        done = []
        for s in steps:
            why = self.step(s)
            if why is not None:
                return done, s, why
            done.append(s)
        return done, None, None
