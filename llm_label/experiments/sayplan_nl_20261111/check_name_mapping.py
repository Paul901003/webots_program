#!/home/cho/.pyenv/versions/llava/bin/python3
"""check_name_mapping.py — 規格「檢查器轉換層」一致性檢查（使用者 2026-11-11 確認 SayPlan 式規格）。
取 T2 retry 版（data/eval/llm_label_plan_t2_stkb_strat_k10_8b_noenv_retry）各 fail_kind 依場景排序的前 2 輪（symbolic/geo/geo_place/
goal_not_reached/feasible/JSON 有則取），共約 10 輪。每輪：
  ① 原 O 版計畫直接 plan_check_g17s.check（本次重跑）；② 計畫 O→名稱後經 sp_names.sp_check。
  斷言：不可執行時 sp 回饋 == o2n(①回饋)；可執行判定 == (①feasible 或 goal_not_reached)；正確 == ①feasible（單目標）。
  另附：① 與檔案內原回饋是否相同（只記錄，不斷言；oracle 若有不確定性會在此顯現）。
另測：計畫寫不認得的名稱、寫 O1 舊格式 → 回饋為 unknown target 並列出名稱。需 move_group（ROS_DOMAIN_ID=59）。
"""
import json, re, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava as PL  # noqa
PL.SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"
import plan_check_g17s as PC  # noqa
import sp_names as SN  # noqa
R = REPO / "data/eval/llm_label_plan_t2_stkb_strat_k10_8b_noenv_retry"
picks, seen = [], {}
for f in sorted(R.glob("*/plans.json")):
    D = json.loads(f.read_text())
    for t in D["tasks"]:
        for r in t["rounds"]:
            k = "feasible" if r["check"]["feasible"] else r["check"]["fail_kind"]
            if seen.get(k, 0) < 2:
                seen[k] = seen.get(k, 0) + 1; picks.append((D["scene"], t, r, k))
print("取樣", {k: v for k, v in seen.items()}, flush=True)
proc = PC.OracleProc(); n_ok = 0
try:
    home = proc.ask(cmd="home")["q"]
    def to_names(plan, idl):
        if not isinstance(plan, list):
            return plan
        return [{k: (SN.o2n(v, idl) if isinstance(v, str) and re.fullmatch(r"O\d+", v) else v) for k, v in st.items()} if isinstance(st, dict) else st for st in plan]
    for sc, t, r, k in picks:
        sg, s0 = PC.load(PL.SG_ROOT / sc / "scene_graph.json", home)
        idl = SN.ids(sg); N = len(sg["nodes"]); goal = (t["a"], t["b"])
        c1 = PC.check(r["plan"], sg, s0, goal, PC.Oracle(proc, sc, N))
        c2 = SN.sp_check(to_names(r["plan"], idl), sg, s0, [goal], PC.Oracle(proc, sc, N), PC)
        exe1 = bool(c1["feasible"] or c1["fail_kind"] == "goal_not_reached")
        assert c2["executable"] == exe1, (sc, k)
        assert c2["correct"] == bool(c1["feasible"]), (sc, k)
        if not exe1:
            assert c2["feedback"] == SN.o2n(c1["feedback"], idl), (c2["feedback"], c1["feedback"])
        same_file = (c1["feedback"] == r["check"]["feedback"])
        n_ok += 1
        print(f"[{k}] {sc} O{t['a']}→O{t['b']} 可執行={c2['executable']} 正確={c2['correct']} 與檔案回饋相同={same_file}\n   O版: {c1['feedback']}\n   名稱: {c2['feedback']}", flush=True)
    sc = picks[0][0]; sg, s0 = PC.load(PL.SG_ROOT / sc / "scene_graph.json", home); idl = SN.ids(sg)
    for bad in ([{"action": "pick", "target": "banana_xx"}, {"action": "done"}], [{"action": "pick", "target": "O1"}, {"action": "done"}]):
        c = SN.sp_check(bad, sg, s0, [(0, 1)], PC.Oracle(proc, sc, len(sg["nodes"])), PC)
        print("不認得名稱測試:", bad[0]["target"], "→", c["feedback"], flush=True)
        assert not c["executable"] and f"unknown target {bad[0]['target']!r}" in c["feedback"] and all(n in c["feedback"] for n in idl)
finally:
    proc.close()
print(f"通過 {n_ok}/{len(picks)} 輪")
