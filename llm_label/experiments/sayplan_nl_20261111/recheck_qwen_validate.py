#!/home/cho/.pyenv/versions/llava/bin/python3
"""recheck_qwen_validate.py — Qwen 正確計畫用「加 ValidateSolution 的 move_group」重新檢查，取得新路徑（2026-11-13 使用者「先做a」）。
⚠ 使用者註明：目前的題目設計不夠嚴謹（T2 分層抽題＋SayPlan 式 5 類描述），本次只是暫時驗證 oracle 修正的效果，不是正式評估。
背景：主線 ompl_planning.yaml 的 response_adapters 缺 ValidateSolution（MoveIt 官方範例皆有），TOTG 重新取樣後的路徑點未再檢查；
  stkb6_scene0409#0 舊路徑 place(O4, O3) 第 14 點碰撞，新 move_group 實測擋下同一點（log：Invalid states at index [ 14 ] out of 28）。
前置：ROS_DOMAIN_ID=59 的 move_group 用 llm_label/moveit/planning_camfix_nodup_validate_launch.py 啟動。
做法：題目與計畫都不變——data/eval/llm_label_plan_sp_p1_qwen14b_v3_remote 中 correct 的 358 題，取 final_plan，
  用與原規劃相同的檢查器（plan_check_g17s_fast，經 sp_names.sp_check；場景圖 llm_label_sg_stkb_world；起始 HOME）重新檢查。
  仍 correct → 新 trajectory 供 Webots 執行（plan_exec_phys.py --traj-src）；不再 correct → 單獨列出，不混入成功率。
  不重跑 LLM（若新 oracle 擋下某題，Qwen 當時拿到的回饋會不同，這類題無法直接比較）。
輸出：同資料夾 recheck_qwen_validate.json（已存在則 raise）；stdout 每題一行。
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17s_fast as PC  # noqa: E402
import sp_names as SN  # noqa: E402

PLAN_ROOT = REPO / "data" / "eval" / "llm_label_plan_sp_p1_qwen14b_v3_remote"
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"
OUT = HERE / "recheck_qwen_validate.json"


def main():
    if OUT.exists():
        raise RuntimeError(f"{OUT} 已存在")
    T = []
    for f in sorted(PLAN_ROOT.glob("*/plans.json")):
        d = json.loads(f.read_text())
        T += [(d["scene"], i, t) for i, t in enumerate(d["tasks"]) if t["correct"]]
    if len(T) != 358:
        raise RuntimeError(f"正確題數 {len(T)} != 358")
    rows = []; proc = PC.OracleProc(); T0 = time.time()
    try:
        home = proc.ask(cmd="home")["q"]
        for k, (sc, ti, t) in enumerate(T):
            sg, s0 = PC.load(SG_ROOT / sc / "scene_graph.json", home)
            if sg["build_meta"]["script"] != "llm_label/build_sg_stkb_world.py":
                raise RuntimeError(f"{sc} 場景圖來源不符")
            orc = PC.Oracle(proc, sc, len(SN.ids(sg)))
            goals = [tuple(g) for g in t.get("goals", [(t["a"], t["b"])])]
            t1 = time.time(); ck = SN.sp_check(t["final_plan"], sg, s0, goals, orc, PC)
            rows.append(dict(scene=sc, task_index=ti, final_plan=t["final_plan"], correct=ck["correct"], executable=ck["executable"],
                             fail_kind=ck["check_o"]["fail_kind"], feedback=ck["feedback"],
                             trajectory=ck["check_o"]["trajectory"] if ck["correct"] else None, oracle_log=orc.log, t=round(time.time() - t1, 1)))
            print(f"[{k + 1}/{len(T)}] {sc}#{ti} correct={ck['correct']} fail={ck['check_o']['fail_kind']} ({rows[-1]['t']}s)", flush=True)
    finally:
        OUT.write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, plan_root=str(PLAN_ROOT.relative_to(REPO)),
                                                       checker="llm_label/plan_check_g17s_fast.py（sp_names.sp_check）",
                                                       move_group="llm_label/moveit/planning_camfix_nodup_validate_launch.py（ValidateSolution）",
                                                       note="題目設計不夠嚴謹，本次只是暫時驗證（使用者 2026-11-13）",
                                                       n=len(rows), complete=len(rows) == 358, t_total=round(time.time() - T0, 1)), rows=rows), ensure_ascii=False))


if __name__ == "__main__":
    main()
