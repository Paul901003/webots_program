#!/home/cho/.pyenv/versions/llava/bin/python3
"""sp_names.py — SayPlan 式自然語言任務（使用者 2026-11-11 確認規格）：節點 id 改用名稱，及名稱 ↔ O 編號互轉。
依據：SayPlan（arXiv 2307.06135）附錄 L 場景圖節點 id 即名稱（coffee_mug、wardrobe1；同類多個加編號 desk1…desk38）。
名稱：PL.gt_noun(原始名) 空白改底線；同場景重名者依 O 編號由小到大加 1、2…（例 cups1、cups2）；不重名者不加。
  斷言：同場景不重複、不等於 "table"、不形如 O<數字>。
場景圖文字：先用 plan_llava_g17.sg_json（關係與 T2 完全相同），再把 O<k> 換成名稱、拿掉 name 欄（id 即名稱）。
檢查器不改（plan_check_g17s）：計畫中的名稱轉成 O<k> 再檢查；回饋中的 O<k> 轉回名稱。不認得的名稱轉成 "?<原字串>"（_node 不接受），
  回饋中的 '?<原字串>' 還原成 '<原字串>'；計畫裡若直接寫 O<k> 也視為不認得（不是本場景的 id）。
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava as PL                       # noqa: E402
import plan_llava_g17 as G17                  # noqa: E402

O_RE = re.compile(r"\bO(\d+)\b")


def ids(sg):
    base = [PL.gt_noun(n["name"]).replace(" ", "_") for n in sg["nodes"]]
    c, k, out = Counter(base), Counter(), []
    for b in base:
        if c[b] > 1:
            k[b] += 1; out.append(f"{b}{k[b]}")
        else:
            out.append(b)
    if len(set(out)) != len(out) or "table" in out or any(re.fullmatch(r"O\d+", x) for x in out):
        raise RuntimeError(f"{sg['scene']} 名稱 id 不合法：{out}")
    return out


def o2n(s, idl):
    def f(m):
        k = int(m.group(1))
        if k >= len(idl):
            raise RuntimeError(f"O{k} 超出 {len(idl)} 個節點：{s!r}")
        return idl[k]
    return O_RE.sub(f, s)


def sg_text(sg):
    idl = ids(sg)
    d = json.loads(G17.sg_json(sg))
    if [n["id"] for n in d["nodes"]] != [f"O{k}" for k in range(len(idl))]:
        raise RuntimeError("sg_json 節點順序非預期")
    nodes = [{"id": idl[k], "state": [o2n(s, idl) for s in n["state"]]} for k, n in enumerate(d["nodes"])]
    return json.dumps({"nodes": nodes}, separators=(", ", ": "))


def plan_to_o(plan, idl):
    """回傳 (O 編號版計畫, 不認得的原字串集合)。非 list / 非 dict 原樣交給檢查器判格式。"""
    if not isinstance(plan, list):
        return plan, set()
    m, unk, out = {n: f"O{k}" for k, n in enumerate(idl)}, set(), []
    for st in plan:
        if not isinstance(st, dict):
            out.append(st); continue
        st = dict(st)
        for key in ("target", "destination"):
            v = st.get(key)
            if not isinstance(v, str) or (key == "destination" and v == "table"):
                continue
            if v in m:
                st[key] = m[v]
            else:
                unk.add(v); st[key] = "?" + v
        out.append(st)
    return out, unk


def fb_to_names(fb, idl, unk):
    if fb is None:
        return None
    ph = {}
    for k, v in enumerate(sorted(unk)):            # 先換成占位符，避免不認得的字串（如 "O1"）被 o2n 轉成名稱
        ph[f"\x00UNK{k}\x00"] = repr(v)
        fb = fb.replace(repr("?" + v), f"\x00UNK{k}\x00")
    if "'?" in fb:
        raise RuntimeError(f"回饋仍含未還原的 '?：{fb!r}")
    fb = o2n(fb, idl)
    for p, v in ph.items():
        fb = fb.replace(p, v)
    return fb


def final_on(plan_o, on0):
    """計畫全部執行後的 on 集合（規則同 plan_check_g17.step：pick 移除 (x,*)；place 到物體 j 加 (x,j)）。"""
    on = set(on0)
    for st in plan_o:
        if st["action"] == "pick":
            x = int(st["target"][1:]); on = {t for t in on if t[0] != x}
        elif st["action"] == "place" and st["destination"] != "table":
            on.add((int(st["target"][1:]), int(st["destination"][1:])))
    return on


def sp_check(plan, sg, s0, goals, oracle, PC):
    """SayPlan 式判定：可執行＝每個動作都通過（含原本 goal_not_reached 的情況）；正確＝可執行且 goals 全部成立。
    回饋只在不可執行時給（SayPlan §3.2 只回饋動作能否執行），O<k> 已換成名稱。"""
    idl = ids(sg)
    plan_o, unk = plan_to_o(plan, idl)
    ck = PC.check(plan_o, sg, s0, goals[0], oracle)
    executable = bool(ck["feasible"] or ck["fail_kind"] == "goal_not_reached")
    correct = False
    if executable:
        on = final_on(plan_o, s0[1])
        if ((goals[0] in on) != bool(ck["feasible"])):
            raise RuntimeError(f"final_on 與檢查器對第一個目標判定不一致：{goals[0]} {sorted(on)} {ck['fail_kind']}")
        correct = all(g in on for g in goals)
    return dict(executable=executable, correct=correct, feedback=None if executable else fb_to_names(ck["feedback"], idl, unk),
                unknown_names=sorted(unk), check_o=ck)
