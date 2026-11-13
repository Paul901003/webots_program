#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""g17f_lost83.py — g17f 驗證第二步（使用者 2026-11-09 確認）：g17c 可行 → g17e 不可行的 83 題，用 plan_check_g17f 重跑參考解。
題目來源：data/eval/llm_label_g17e_lost_diag/replay.json（g17e_lost_diag.py；含 ref_plan）。
輸出：data/eval/llm_label_g17f_lost83/result.json（已存在則 raise）：每題 feasible/fail_step/feedback＋每次 oracle 呼叫完整回應（去 traj）。
用法：ROS_DOMAIN_ID=59 本檔
"""
import datetime
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(REPO / "llm_label" / "experiments" / "g17_t2_pilot_20261108"))
import plan_check_g17f as PC                  # noqa: E402
from g17e_lost_diag import strip              # noqa: E402

OUT = REPO / "data" / "eval" / "llm_label_g17f_lost83"
SRC = REPO / "data" / "eval" / "llm_label_g17e_lost_diag" / "replay.json"
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_perview"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    R = json.loads(SRC.read_text())["tasks"]
    if len(R) != 83:
        raise RuntimeError(len(R))
    res, t0 = {}, time.perf_counter()
    proc = PC.OracleProc()
    try:
        home = proc.ask(cmd="home")["q"]
        for i, (k, t) in enumerate(R.items()):
            sg, s0 = PC.load(SG_ROOT / t["scene"] / "scene_graph.json", home)
            o = PC.Oracle(proc, t["scene"], len(sg["nodes"]))
            T0 = time.perf_counter()
            ck = PC.check(t["ref_plan"], sg, s0, (t["a"], t["b"]), o)
            res[k] = dict(scene=t["scene"], a=t["a"], b=t["b"], condition=t["condition"], feasible=ck["feasible"], fail_step=ck["fail_step"],
                          feedback=ck["feedback"], t=round(time.perf_counter() - T0, 1), log=strip(o.log))
            print(f"[{i + 1}/83] {k} feasible={ck['feasible']} {ck['feedback']} ({res[k]['t']}s)", flush=True)
    finally:
        proc.close()
    meta = dict(script=str(Path(__file__).relative_to(REPO)), built=datetime.datetime.now().isoformat(timespec="seconds"),
                src=str(SRC.relative_to(REPO)), checker="llm_label/plan_check_g17f.py", n=len(res),
                n_feasible=sum(r["feasible"] for r in res.values()), t_total=round(time.perf_counter() - t0, 1))
    (OUT / "result.json").write_text(json.dumps(dict(build_meta=meta, tasks=res), ensure_ascii=False, indent=1))
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
