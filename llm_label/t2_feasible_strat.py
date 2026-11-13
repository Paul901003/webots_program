#!/home/cho/.pyenv/versions/llava/bin/python3
"""t2_feasible_strat.py — T2 分層抽題篩可行（使用者 2026-11-10：每格 k 題可行、可重現、加題往後接）。
輸入：data/eval/llm_label_tasks_t2_stkb_strat/candidates.json（t2_candidates_strat.py；格內已依 sha256 key 排序）。
場景圖：data/eval/llm_label_sg_stkb_world（主程式與 oracle 兩邊都讀這裡；oracle＝exec/grasp_oracle_g17h_lazy_sgw.py）。
檢查：plan_check_g17h_lazy 的 check/load（規則同 t2_feasible_g17h_lazy，只換 oracle 路徑與場景圖根目錄），起始姿態 HOME。
--oracle：預設 exec/grasp_oracle_g17h_lazy_sgw.py；2026-11-10 起正式用 exec/grasp_oracle_g17h_lazy_mm2_sgw.py（面積取到 1 mm² 排序）。
模式：
  --mode fill --k K：每格依序篩，湊滿 K 題可行即停（格內候選用完也停）；記每格篩了幾題（n_screened），之後加題從第 n_screened 個往後接。
  --mode fixed --n N：每格取前 N 個候選全篩（不論可行與否），用於重跑一致性檢查。
輸出：data/eval/<out-root>/{tasks.json, progress.jsonl}（已存在則 raise）。
用法：ROS_DOMAIN_ID=59 llm_label/t2_feasible_strat.py --mode fill --k 10 --out-root llm_label_tasks_t2_stkb_strat_k10
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17h_lazy as PC                  # noqa: E402
import t2_feasible_g17h_lazy as F                  # noqa: E402  (steps_log)

SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"
SRC = REPO / "data" / "eval" / "llm_label_tasks_t2_stkb_strat" / "candidates.json"
ORACLE = REPO / "llm_label" / "exec" / "grasp_oracle_g17h_lazy_sgw.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("fill", "fixed"), required=True)
    ap.add_argument("--k", type=int); ap.add_argument("--n", type=int)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--oracle", default=str(ORACLE.relative_to(REPO)), help="oracle 路徑（相對 repo）；rep1/rep2 用預設 g17h_lazy_sgw")
    a = ap.parse_args()
    if (a.mode == "fill") != (a.k is not None) or (a.mode == "fixed") != (a.n is not None):
        raise SystemExit("fill 要 --k；fixed 要 --n")
    out = REPO / "data" / "eval" / a.out_root
    if out.exists():
        raise FileExistsError(out)
    C = json.loads(SRC.read_text())
    out.mkdir(parents=True)
    prog = open(out / "progress.jsonl", "w")
    oracle = REPO / a.oracle
    proc = PC.OracleProc(oracle)
    recs, cells, t_start = [], {}, time.perf_counter()
    try:
        home = proc.ask(cmd="home")["q"]
        sgs = {}
        for cell in sorted(C["cells"]):
            L = C["cells"][cell]; nf = ns = 0
            for t in L:
                if a.mode == "fill" and nf >= a.k or a.mode == "fixed" and ns >= a.n:
                    break
                sc = t["scene"]
                if sc not in sgs:
                    sgs[sc] = PC.load(SG_ROOT / sc / "scene_graph.json", home)
                    if sgs[sc][0]["build_meta"]["script"] != "llm_label/build_sg_stkb_world.py":
                        raise RuntimeError(f"{sc}: 主程式讀到的場景圖不是 build_sg_stkb_world.py 產的")
                sg, s0 = sgs[sc]
                T0 = time.perf_counter()
                o = PC.Oracle(proc, sc, len(sg["nodes"]))
                ck = PC.check(t["ref_plan"], sg, s0, (t["a"], t["b"]), o)
                dt = time.perf_counter() - T0
                ref = {k: v for k, v in ck.items() if k != "trajectory"}
                rec = dict(t, cell=cell, rank=ns, feasible=ck["feasible"], ref_check=ref, t_ref=dt, oracle_steps=F.steps_log(o.log))
                recs.append(rec); ns += 1; nf += bool(ck["feasible"])
                prog.write(json.dumps(dict(cell=cell, rank=rec["rank"], scene=sc, a=t["a"], b=t["b"], feasible=ck["feasible"],
                                           fail_kind=ref["fail_kind"], feedback=ref["feedback"], t=round(dt, 1))) + "\n"); prog.flush()
                print(f"[{cell} #{rec['rank']}] {sc} O{t['a']}→O{t['b']} feasible={ck['feasible']} {ref['fail_kind']} {ref['feedback']} "
                      f"({dt:.1f}s) 可行 {nf}", flush=True)
            cells[cell] = dict(n_candidates=len(L), n_screened=ns, n_feasible=nf,
                               filled=None if a.mode == "fixed" else nf >= a.k)
    finally:
        proc.close(); prog.close()
    meta = dict(script="llm_label/t2_feasible_strat.py", built=datetime.datetime.now().isoformat(timespec="seconds"), mode=a.mode,
                k=a.k, n=a.n, source=str(SRC.relative_to(REPO)), source_meta=C["build_meta"], scene_graph_root=str(SG_ROOT.relative_to(REPO)),
                checker="llm_label/plan_check_g17h_lazy.py（check/load）", oracle=a.oracle + "（FCL＋nodup，ROS_DOMAIN_ID=59）",
                home_deg=home, cells=cells, n_screened=len(recs), n_feasible=sum(r["feasible"] for r in recs),
                t_total=round(time.perf_counter() - t_start, 1),
                resume="加題：每格從 rank＝n_screened 的候選往後接（candidates.json 順序）",
                limit="參考解只是一種解法；失敗不代表所有解法都失敗")
    (out / "tasks.json").write_text(json.dumps(dict(build_meta=meta, records=recs), indent=1, ensure_ascii=False))
    print(json.dumps({k: meta[k] for k in ("n_screened", "n_feasible", "t_total")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
