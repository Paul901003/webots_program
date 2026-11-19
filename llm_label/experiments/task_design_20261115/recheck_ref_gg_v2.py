#!/home/cho/.pyenv/versions/llava/bin/python3
"""recheck_ref_gg_v2.py — G-G v2 規劃中「篩題通過、規劃時同計畫卻失敗」的題，重複檢查同一計畫 N 次（使用者 2026-11-19「做1」）。★ 新檔。
對象：--scene＋--key（題目 key 前綴，取自 k20_v2 tasks.json；須恰好對到 1 題，否則 raise）。
兩條判定路徑各跑 --n 次（每次 reset → home_check → 檢查，與篩題／規劃相同）：
  (a) 篩題路徑：screen_formal.py 第 94–111 行同法——ref_plan 以 sp_names.ids 轉名稱 → sp_names.sp_check。
  (b) 規劃路徑：plan_formal_gg_v2.py 同法——LLM 第 1 輪計畫（讀 llm_label_plan_formal_gg_v2 輸出）→ sp_names_formal_v2.sp_check（idl＝SF2.ids）。
oracle／檢查器／move_group 參數與篩題、規劃完全相同（grasp_oracle_formal.py、plan_check_g17s_fast_round_official、check_mg 斷言）。
不改任何判定；只記每次 correct、executable、fail_kind、feedback。
輸出：recheck_runs/<scene>_n<N>.json（已存在 raise）。
"""
import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(REPO / "llm_label" / "remote")); sys.path.insert(0, str(HERE))
import plan_check_g17s_fast_round_official as PC  # noqa: E402
import sp_names as SN                             # noqa: E402
import sp_names_formal_v2 as SF2                  # noqa: E402
import screen_formal as SCR                       # noqa: E402

TASKS = REPO / "data" / "eval" / "llm_label_tasks_formal_k20_v2" / "tasks.json"
PLAN_ROOT = REPO / "data" / "eval" / "llm_label_plan_formal_gg_v2"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--key", required=True); ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    out = HERE / "recheck_runs" / f"{a.scene}_{a.key[:16]}_n{a.n}.json"
    if out.exists():
        raise FileExistsError(out)
    T = [t for t in json.loads(TASKS.read_text())["tasks"] if t["scene"] == a.scene and t["key"].startswith(a.key)]
    if len(T) != 1:
        raise ValueError(f"{a.scene}: {len(T)} 題（需恰 1 題）")
    t = T[0]
    rec = json.loads((PLAN_ROOT / a.scene / f"{t['key'][:16]}.json").read_text())["task"]
    llm_plan = rec["rounds"][0]["plan"]
    pv = SCR.check_mg()
    os.environ["ORACLE_PRELOAD"] = a.scene
    proc = PC.OracleProc(oracle_path=SCR.ORACLE)
    R = []
    try:
        home = proc.ask(cmd="home")["q"]
        sg, s0 = PC.load(REPO / "data" / "eval" / SCR.SG_ROOT[t["group"]] / a.scene / "scene_graph.json", home)
        idl = SN.ids(sg)
        if [idl[t["a"]], idl[t["b"]]] != [t["id_a"], t["id_b"]]:
            raise RuntimeError("ids 與題目不符")
        ref_n = [dict(st, **{k: (st[k] if st[k] == "table" else idl[int(st[k][1:])]) for k in ("target", "destination") if k in st}) for st in t["ref_plan"]]
        idf = SF2.ids(sg, SF2.named_nodes(t))
        for path, plan in (("screen_ref", ref_n), ("plan_llm_r1", llm_plan)):
            for i in range(a.n):
                rs = proc.ask(cmd="reset"); hc = proc.ask(cmd="home_check", scene=a.scene)
                if not hc["valid"]:
                    raise RuntimeError("home_check 不通過")
                orc = PC.Oracle(proc, a.scene, len(idl)); t1 = time.time()
                ck = (SN.sp_check(plan, sg, s0, [(t["a"], t["b"])], orc, PC) if path == "screen_ref"
                      else SF2.sp_check(plan, sg, s0, [(t["a"], t["b"])], orc, PC, idf))
                R.append(dict(path=path, i=i, plan=plan, correct=ck["correct"], executable=ck["executable"],
                              fail_kind=ck["check_o"]["fail_kind"], feedback=ck["feedback"], t=round(time.time() - t1, 3)))
                print(f"{path} #{i} correct={ck['correct']} fail={ck['check_o']['fail_kind']} fb={ck['feedback']}", flush=True)
    finally:
        proc.close()
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(task={k: v for k, v in t.items() if k != "screen"}, screen_record=t.get("screen"), runs=R, build_meta=dict(
        script="llm_label/experiments/task_design_20261115/recheck_ref_gg_v2.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        n=a.n, oracle=str(SCR.ORACLE.relative_to(REPO)), move_group_params=pv, ros_domain_id=os.environ.get("ROS_DOMAIN_ID"))),
        indent=1, ensure_ascii=False))
    print("寫入", out)


if __name__ == "__main__":
    main()
