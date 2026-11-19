#!/home/cho/.pyenv/versions/llava/bin/python3
"""sp_names_formal.py — 正式題目的場景圖節點 id（TASK_SPEC.md §12 #9、§15，使用者 2026-11-16 確認）。sp_names.py 不改。
規則：指令裡出現的節點帶名稱 id（＝sp_names.ids 的值，含重名編號）：B、描述的錨點（desc.anchor，int 或 list）、type=name 時的 A。
  其他節點依 O 編號由小到大給 obj1、obj2…。斷言：id 不重複、不等於 "table"、不形如 O<數字>、名稱 id 不形如 obj<數字>。
場景圖文字：同 sp_names.sg_text（plan_llava_g17.sg_json 的 O<k> 換 id、拿掉 name 欄），只是 id 換成本檔規則。
檢查：同 sp_names.sp_check，只是 id 清單由呼叫端給（名稱↔O<k> 轉換沿用 sp_names.plan_to_o / fb_to_names / final_on）。
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava_g17 as G17                  # noqa: E402
import sp_names as SN                         # noqa: E402

CODE_RE = re.compile(r"obj\d+")


def named_nodes(t):
    """題目紀錄 → 帶名稱的節點集合。"""
    d = t["desc"]
    anc = d.get("anchor")
    anc = [] if anc is None else ([anc] if isinstance(anc, int) else list(anc))
    s = {t["b"], *anc}
    if t["type"] == "name":
        s.add(t["a"])
    return s


def ids(sg, named):
    base = SN.ids(sg)
    if not set(named) <= set(range(len(base))):
        raise RuntimeError(f"{sg['scene']} 帶名稱節點超出範圍：{sorted(named)}")
    out, j = [], 0
    for k, b in enumerate(base):
        if k in named:
            if CODE_RE.fullmatch(b):
                raise RuntimeError(f"{sg['scene']} 名稱 id {b} 形如代號")
            out.append(b)
        else:
            j += 1; out.append(f"obj{j}")
    if len(set(out)) != len(out) or "table" in out or any(re.fullmatch(r"O\d+", x) for x in out):
        raise RuntimeError(f"{sg['scene']} id 不合法：{out}")
    return out


def sg_text(sg, idl):
    d = json.loads(G17.sg_json(sg))
    if [n["id"] for n in d["nodes"]] != [f"O{k}" for k in range(len(idl))]:
        raise RuntimeError("sg_json 節點順序非預期")
    nodes = [{"id": idl[k], "state": [SN.o2n(s, idl) for s in n["state"]]} for k, n in enumerate(d["nodes"])]
    return json.dumps({"nodes": nodes}, separators=(", ", ": "))


def sp_check(plan, sg, s0, goals, oracle, PC, idl):
    """同 sp_names.sp_check（逐行），id 清單改由參數給。"""
    plan_o, unk = SN.plan_to_o(plan, idl)
    ck = PC.check(plan_o, sg, s0, goals[0], oracle)
    executable = bool(ck["feasible"] or ck["fail_kind"] == "goal_not_reached")
    correct = False
    if executable:
        on = SN.final_on(plan_o, s0[1])
        if ((goals[0] in on) != bool(ck["feasible"])):
            raise RuntimeError(f"final_on 與檢查器對第一個目標判定不一致：{goals[0]} {sorted(on)} {ck['fail_kind']}")
        correct = all(g in on for g in goals)
    return dict(executable=executable, correct=correct, feedback=None if executable else SN.fb_to_names(ck["feedback"], idl, unk),
                unknown_names=sorted(unk), check_o=ck)
