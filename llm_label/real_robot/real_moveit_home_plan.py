#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""real_moveit_home_plan.py — SPEC_R8c_home_return.md §3：失敗後回拍照 HOME 的規劃（容器內、move_group 已由 run_with_move_group_range_bracket_v2.sh 開好）。★ 新檔（2026-12-16）。
讀 <od>/req.json {q_deg, goal_deg} → faithful_v5_round.Server（＝規劃 oracle 用的 MoveIt 客戶端：plan_joint＝RRT、場景物體 3 cm 放大＋TABLE_PAD、ValidateSolution、失敗重規劃 ≤5 次）
→ 場景不放任何物體（使用者已人工清開；本程式不知道桌上物體）→ plan_joint（finger 0＝張爪；PLAN_TIME／PLAN_ATTEMPTS＝grasp_llm3.py:34，同規劃的 RRT）→ 寫 <od>/plan.json。
用法（容器內）：real_moveit_home_plan.py <od>"""
import datetime, json, sys, time
from pathlib import Path
EXEC = Path("/home/cho/webots_program_arm/llm_label/exec"); sys.path.insert(0, str(EXEC))
import faithful_v5_round as F5   # noqa: E402
import grasp_llm3 as GL          # noqa: E402

od = Path(sys.argv[1]); req = json.loads((od / "req.json").read_text()); out = od / "plan.json"
if out.exists():
    raise FileExistsError(out)
S = F5.Server(); t0 = time.perf_counter()
try:
    S.clear(); w = S.scene([], []); S.acm(); S.ctx = set()
    r = S.rpc(cmd="plan_joint", start=dict(q=[float(v) for v in req["q_deg"]], finger=0.0), goal_deg=[float(v) for v in req["goal_deg"]],
              planning_time=GL.PLAN_TIME, attempts=GL.PLAN_ATTEMPTS)
    plan_log = list(S.plan_log)
finally:
    S.close()
res = dict(ok=bool(r["ok"]), points=r.get("points"), times=r.get("times"), error_code=r.get("error_code"), precheck=r.get("precheck"),
           contacts=(r.get("contacts") or [])[:6], plan_log=plan_log, world=w, t_plan=round(time.perf_counter() - t0, 3),
           build_meta=dict(script="llm_label/real_robot/real_moveit_home_plan.py", spec="SPEC_R8c_home_return.md §3", req=req,
                           server="exec/faithful_v5_round.Server", planning_time=GL.PLAN_TIME, attempts=GL.PLAN_ATTEMPTS, finger=0.0, objects="無",
                           built=datetime.datetime.now().isoformat(timespec="seconds")))
out.write_text(json.dumps(res))
print(f"[real_moveit_home_plan] ok={res['ok']} 點數={len(res['points'] or [])} t={res['t_plan']} s", flush=True)
