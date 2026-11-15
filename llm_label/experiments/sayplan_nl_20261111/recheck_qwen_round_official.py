#!/home/cho/.pyenv/versions/llava/bin/python3
"""recheck_qwen_round_official.py — 同 recheck_qwen_round_noref.py，checker 換成 plan_check_g17s_fast_round_official（IK 公式改官方 UR5e 尺寸；使用者 2026-11-15「好」）。原說明：recheck_qwen_round_noref.py — 同 recheck_qwen_round.py，checker 換成 plan_check_g17s_fast_round_noref（拿掉我自行加的預備點精修；使用者 2026-11-15「好」）。原說明：recheck_qwen_round.py — 同 recheck_qwen_box3cm_prep_v2.py，checker 換成 plan_check_g17s_fast_round
（exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_round.py＋exec/faithful_v5_round.py：圓角方塊歐式 3 cm、交接點 d 封閉式（exec/prep_d_round.py）、
預備點 MoveIt 精修、RRT 起終點預檢、外層重試 MAX_PLAN＝5（同 v4）；使用者 2026-11-15「好」）。
每題：reset → home_check（初始場景全部物體圓角＋TABLE_PAD 下 HOME 是否有效）；HOME 無效 → 不執行，記 fail_kind="home_violates_margin"、
  correct=False、executable=False、home=contacts（使用者：起點不符 3 cm 的題目不執行）。reset、home_check 不計入 t。
前置：ROS_DOMAIN_ID 指定的 move_group 須為 llm_label/moveit/planning_camfix_nodup_validate_lvsf_totg_launch.py
  （LLM_LVSF=3.6e-4、LLM_TOTG_PATH_TOL=0.01），啟動前讀回參數斷言。
以下為 v2 原說明：
recheck_qwen_box3cm_prep_v2.py — 同 recheck_qwen_box3cm_prep.py，checker 換成 plan_check_g17s_fast_box3：每題開始先送 reset（清掉跨題 FK 記錄；固定格點啟動時已算好，見 exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_box3.py），reset 不計入 t；加 --reverse（題目反序，驗證時間與順序無關）。使用者 2026-11-14。以下為原說明：同 recheck_qwen_box3cm.py，只把 checker 換成 plan_check_g17s_fast_box2（夾取預備點距離由安全距離推得，見 exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_box2.py；使用者 2026-11-14）。以下為原說明：同 recheck_qwen_pad3cm.py（題目、計畫、檢查器規則、move_group 全部相同），只把 oracle 換成方塊版
（plan_check_g17s_fast_box → exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_box → exec/faithful_v4_box；使用者 2026-11-14）。
⚠ 使用者註明：目前的題目設計不夠嚴謹，本次只是暫時驗證，不是正式評估。
規格（faithful_v4_box.py）：MoveIt 場景物體＝直立方塊（同 grasp_g17e.BBox）；RRT 段全部放大 3 cm＋TABLE_PAD（桌子放大 3 cm）；
  直線段與姿態檢查：pick 的目標物＋支撐物、place 的夾著的物體＋B 用原尺寸，其餘放大，無 TABLE_PAD；機器人不加 padding。3 cm 為使用者指定。
驗證（scratchpad box_verify*.py，2026-11-14）：放大方塊臨界距離 30.029 mm；TABLE_PAD 29.993 mm；替換後 ACM 允許保留（含負對照）；
  夾著方塊單次 check 0.22–0.33 ms。
前置：ROS_DOMAIN_ID=59 的 move_group（planning_camfix_nodup_validate_launch.py，ValidateSolution），link padding 全 0（客戶端啟動時斷言）。
每題時間 t＝sp_check 呼叫前後（場景與夾爪幾何已在 oracle 啟動時載入，見 t_oracle_start）。
用法：--only scene#i[,scene#i...]（小子集）、--out 檔名（同資料夾；已存在則 raise）。不給 --only＝全部 358 題，預設輸出 recheck_qwen_box3cm.json。
"""
import argparse
import os
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17s_fast_round_official as PC  # noqa: E402
import sp_names as SN  # noqa: E402

PLAN_ROOT = REPO / "data" / "eval" / "llm_label_plan_sp_p1_qwen14b_v3_remote"
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--out", required=True); ap.add_argument("--reverse", action="store_true")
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
    if a.reverse:
        T = T[::-1]
    import subprocess
    pv = {}
    for name in ("ompl.ur5e_arm.longest_valid_segment_fraction", "ompl.totg.path_tolerance"):
        out = subprocess.run(["ros2", "param", "get", "/move_group", name], capture_output=True, text=True).stdout.strip()
        pv[name] = out
    if "0.00036" not in pv["ompl.ur5e_arm.longest_valid_segment_fraction"] or "0.01" not in pv["ompl.totg.path_tolerance"]:
        raise RuntimeError(f"move_group 參數不符：{pv}")
    os.environ["ORACLE_PRELOAD"] = ",".join(sorted({sc for sc, _, _ in T}))   # 固定資料啟動時載入，不計入每題時間
    t_s = time.time(); rows = []; proc = PC.OracleProc(); t_oracle_start = round(time.time() - t_s, 1); T0 = time.time()
    try:
        home = proc.ask(cmd="home")["q"]
        for k, (sc, ti, t) in enumerate(T):
            sg, s0 = PC.load(SG_ROOT / sc / "scene_graph.json", home)
            if sg["build_meta"]["script"] != "llm_label/build_sg_stkb_world.py":
                raise RuntimeError(f"{sc} 場景圖來源不符")
            rs = proc.ask(cmd="reset")
            hc = proc.ask(cmd="home_check", scene=sc)
            if not hc["valid"]:
                rows.append(dict(scene=sc, task_index=ti, final_plan=t["final_plan"], correct=False, executable=False,
                                 fail_kind="home_violates_margin", feedback=None, trajectory=None, oracle_log=[], reset=rs, home=hc, t=None))
                print(f"[{k + 1}/{len(T)}] {sc}#{ti} HOME 不符 3 cm，不執行 {hc['contacts'][:3]}", flush=True)
                continue
            orc = PC.Oracle(proc, sc, len(SN.ids(sg)))
            goals = [tuple(g) for g in t.get("goals", [(t["a"], t["b"])])]
            t1 = time.time(); ck = SN.sp_check(t["final_plan"], sg, s0, goals, orc, PC)
            rows.append(dict(scene=sc, task_index=ti, final_plan=t["final_plan"], correct=ck["correct"], executable=ck["executable"],
                             fail_kind=ck["check_o"]["fail_kind"], feedback=ck["feedback"],
                             trajectory=ck["check_o"]["trajectory"] if ck["correct"] else None, oracle_log=orc.log, reset=rs, home=hc, t=round(time.time() - t1, 3)))
            print(f"[{k + 1}/{len(T)}] {sc}#{ti} correct={ck['correct']} fail={ck['check_o']['fail_kind']} ({rows[-1]['t']}s)", flush=True)
    finally:
        OUT.write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, plan_root=str(PLAN_ROOT.relative_to(REPO)),
                                                       checker="llm_label/plan_check_g17s_fast_round_official.py（sp_names.sp_check）", collision="exec/faithful_v5_round.py＋exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_round_official.py＋exec/prep_d_round.py", prep_refine=False, ik_chain="exec/ik_ur5e_official.py（官方 UR5e DH）", move_group_params=pv, only=a.only, reverse=a.reverse, reset="每題 sp_check 前送 reset、home_check（不計入 t）",
                                                       move_group="llm_label/moveit/planning_camfix_nodup_validate_lvsf_totg_launch.py（ValidateSolution）",
                                                       note="題目設計不夠嚴謹，本次只是暫時驗證（使用者 2026-11-13）",
                                                       n=len(rows), complete=len(rows) == len(T), t_oracle_start=t_oracle_start, n_scenes_preloaded=len({sc for sc, _, _ in T}), t_total=round(time.time() - T0, 1)), rows=rows), ensure_ascii=False))


if __name__ == "__main__":
    main()
