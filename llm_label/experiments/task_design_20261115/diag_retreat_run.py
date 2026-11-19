#!/home/cho/.pyenv/versions/llava/bin/python3
"""diag_retreat_run.py — 項目 C：nb4_scene0421 參考解放置後往上退失敗，找出擋住的原因（使用者 2026-11-19「照順序做」）。★ 新檔。
做法：與 recheck_ref_gg_v2.py 的篩題路徑相同（reset → home_check → sp_names.sp_check(ref_plan)），只把 oracle 換成
  llm_label/exec/grasp_oracle_formal_diagretreat.py（判定不變，只在 cartesian_retreat 失敗時附 retreat_diag）。
必須經 run_with_move_group.sh 執行（新開 move_group、跑完關掉）。
輸出：diag_runs/<scene>_<key16>_retreat.json（已存在 raise）。
"""
import argparse
import datetime
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(REPO / "llm_label" / "remote")); sys.path.insert(0, str(HERE))
import plan_check_g17s_fast_round_official as PC  # noqa: E402
import sp_names as SN                             # noqa: E402
import screen_formal as SCR                       # noqa: E402

ORACLE = REPO / "llm_label" / "exec" / "grasp_oracle_formal_diagretreat.py"
TASKS = REPO / "data" / "eval" / "llm_label_tasks_formal_k20_v2" / "tasks.json"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--key", required=True)
    a = ap.parse_args()
    out = HERE / "diag_runs" / f"{a.scene}_{a.key[:16]}_retreat.json"
    if out.exists():
        raise FileExistsError(out)
    T = [t for t in json.loads(TASKS.read_text())["tasks"] if t["scene"] == a.scene and t["key"].startswith(a.key)]
    if len(T) != 1:
        raise ValueError(f"{len(T)} 題")
    t = T[0]
    pv = SCR.check_mg()
    os.environ["ORACLE_PRELOAD"] = a.scene
    proc = PC.OracleProc(oracle_path=ORACLE)
    try:
        home = proc.ask(cmd="home")["q"]
        sg, s0 = PC.load(REPO / "data" / "eval" / SCR.SG_ROOT[t["group"]] / a.scene / "scene_graph.json", home)
        idl = SN.ids(sg)
        plan_n = [dict(st, **{k: (st[k] if st[k] == "table" else idl[int(st[k][1:])]) for k in ("target", "destination") if k in st})
                  for st in t["ref_plan"]]
        proc.ask(cmd="reset"); hc = proc.ask(cmd="home_check", scene=a.scene)
        orc = PC.Oracle(proc, a.scene, len(idl))
        ck = SN.sp_check(plan_n, sg, s0, [(t["a"], t["b"])], orc, PC)
    finally:
        proc.close()
    print(f"correct={ck['correct']} fail={ck['check_o']['fail_kind']} fb={ck['feedback']}")
    for e in orc.log:
        if e.get("cmd") != "place":
            continue
        for at in e.get("attempts", []):
            dg = at.get("retreat_diag")
            if not dg:
                continue
            print(f"retreat fraction={dg['fraction']} d={dg['d']}")
            if "q_last" in dg:
                print(f"  q_last valid={dg['q_last']['valid']} contacts={dg['q_last']['contacts']}")
            for s in dg["steps"]:
                print(f"  s={s['s']:.2f} ik={s['ik']} valid={s.get('valid')} contacts={s.get('contacts')}")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(task={k: v for k, v in t.items() if k != "screen"}, home=hc, correct=ck["correct"],
                                   fail_kind=ck["check_o"]["fail_kind"], feedback=ck["feedback"], oracle_log=orc.log, build_meta=dict(
        script="llm_label/experiments/task_design_20261115/diag_retreat_run.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        oracle=str(ORACLE.relative_to(REPO)), move_group="新開（run_with_move_group.sh）", move_group_params=pv)), indent=1, ensure_ascii=False))
    print("寫入", out)


if __name__ == "__main__":
    main()
