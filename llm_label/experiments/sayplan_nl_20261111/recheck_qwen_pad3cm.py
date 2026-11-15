#!/home/cho/.pyenv/versions/llava/bin/python3
"""recheck_qwen_pad3cm.py — 同 recheck_qwen_validate.py（題目、計畫、檢查器規則、move_group 全部相同），只把 oracle 換成
依段落切換 3 cm padding 的版本（plan_check_g17s_fast_pad → exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_pad → exec/faithful_v3_pad；使用者 2026-11-14）。
⚠ 使用者註明：目前的題目設計不夠嚴謹，本次只是暫時驗證，不是正式評估。
padding 規格（faithful_v3_pad.py）：RRT（plan_joint）＝手臂 7 link＋camera_link＋夾爪 11 link＋tool0（夾著的物體）3 cm；
  直線段與姿態檢查（cartesian、check）＝手臂 7 link＋camera_link 3 cm，夾爪、tool0 為 0；table_link 一律 0。3 cm 為使用者指定，無文獻依據。
已知限制（2026-11-14 正對照，scratchpad pad_ctrl*.py）：MoveIt 網格 padding＝頂點沿頂點法向量外推；8 頂點方塊平面方向只推出 17.32 mm，
  pudding_box 原始網格（8452 頂點）30.07 mm、夾爪下方 30.03 mm；粗網格連桿實際距離可能 < 3 cm（未量）。
前置：ROS_DOMAIN_ID=59 的 move_group 用 llm_label/moveit/planning_camfix_nodup_validate_launch.py 啟動（ValidateSolution）。
  ⚠ padding 會留在該 move_group 的場景中，跑完後要重啟 move_group 才能做無 padding 的檢查。
用法：--only scene#i[,scene#i...]（小子集）、--out 檔名（同資料夾；已存在則 raise）。不給 --only＝全部 358 題，預設輸出 recheck_qwen_pad3cm.json。
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17s_fast_pad as PC  # noqa: E402
import sp_names as SN  # noqa: E402

PLAN_ROOT = REPO / "data" / "eval" / "llm_label_plan_sp_p1_qwen14b_v3_remote"
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--out", default="recheck_qwen_pad3cm.json")
    a = ap.parse_args()
    OUT = HERE / a.out
    if OUT.exists():
        raise RuntimeError(f"{OUT} 已存在")
    T = []
    for f in sorted(PLAN_ROOT.glob("*/plans.json")):
        d = json.loads(f.read_text())
        T += [(d["scene"], i, t) for i, t in enumerate(d["tasks"]) if t["correct"]]
    if len(T) != 358:
        raise RuntimeError(f"正確題數 {len(T)} != 358")
    if a.only:
        want = [tuple(s.split("#")) for s in a.only.split(",")]
        T = [x for x in T if (x[0], str(x[1])) in set(want)]
        if len(T) != len(want):
            raise RuntimeError(f"--only 找到 {len(T)} 題 != {len(want)}")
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
                                                       checker="llm_label/plan_check_g17s_fast_pad.py（sp_names.sp_check）", padding="exec/faithful_v3_pad.py（RRT：手臂＋相機＋夾爪＋tool0 0.03；直線/檢查：手臂＋相機 0.03；table 0）", only=a.only,
                                                       move_group="llm_label/moveit/planning_camfix_nodup_validate_launch.py（ValidateSolution）",
                                                       note="題目設計不夠嚴謹，本次只是暫時驗證（使用者 2026-11-13）",
                                                       n=len(rows), complete=len(rows) == len(T), t_total=round(time.time() - T0, 1)), rows=rows), ensure_ascii=False))


if __name__ == "__main__":
    main()
