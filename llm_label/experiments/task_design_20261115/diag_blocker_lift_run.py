#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_blocker_lift_run.py — SPEC_blocker_feedback_stats.md §2-B 重跑部分（使用者 2026-12-09「都跑」）。★ 新檔。
B1（RESULT_blocker_feedback_B1.json）裡有「cartesian_lift（未知）」候選的不可夾 grasp 紀錄 → 依 (scene, target, present, moved, on, q) 去重 →
每個查詢新開一個 diag_blocker_lift_oracle.py 程序（PP_BBOX_TAG、ORACLE_PRELOAD＝該場景），送原請求一行、讀回結果。
一致性（不符就 raise）：graspable、summary.cand_outcomes、summary.attempt_gates、每個候選 gate 與 attempts 的 (gate, stage) 序列與原紀錄完全相同；
  診斷筆數 ＝ attempt_gates 中 no_path:cartesian_lift＋no_path:cartesian_lift_max 次數；掛鉤 patched＝True。
需在 run_with_move_group_range.sh（LLM_RRTC_RANGE＝0.2、ROS_DOMAIN_ID＝60）內執行。輸出 RESULT_blocker_feedback_B2.json（已存在 raise）。
用法：diag_blocker_lift_run.py [--limit N]
"""
import argparse, datetime, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
EV = HERE.parents[2] / "data" / "eval"
ROOT = "llm_label_plan_formal_pp_bbox_mpdp005_range0p2"
TAG = "occmalisBCEmpdp005p9_drop50"
WRAP = HERE / "diag_blocker_lift_oracle.py"
OUT = HERE / "RESULT_blocker_feedback_B2.json"
LOGD = HERE / "logs" / "diag_blocker_lift"
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); a = ap.parse_args()
if OUT.exists():
    raise FileExistsError(OUT)
if os.environ.get("ROS_DOMAIN_ID") != "60" or os.environ.get("LLM_RRTC_RANGE") != "0.2":
    raise RuntimeError("要在 run_with_move_group_range.sh（ROS_DOMAIN_ID=60、LLM_RRTC_RANGE=0.2）內執行")
B1 = json.loads((HERE / "RESULT_blocker_feedback_B1.json").read_text())
keys = sorted({r["key"] for r in B1["grasp_records"] if r["n_unknown"]})
Q = {}
for k in keys:
    fs = list((EV / ROOT).glob(f"*/{k}*.json"))
    if len(fs) != 1:
        raise RuntimeError(f"{k}: 找到 {len(fs)} 個紀錄檔")
    d = json.loads(fs[0].read_text())
    if not d["build_meta"]["oracle"].endswith("_exact_bbox_rangemax.py") or d["build_meta"]["pp_bbox_tag"] != TAG:
        raise RuntimeError(f"{k}: oracle／tag 不符 {d['build_meta']['oracle']} {d['build_meta']['pp_bbox_tag']}")
    for o in d["task"]["oracle_llm"]:
        if o["cmd"] != "grasp" or o.get("graspable") is not False:
            continue
        if not any(x.startswith("no_path:cartesian_lift") for x in o["summary"]["attempt_gates"]):
            continue
        req = {x: o[x] for x in ("cmd", "scene", "target", "present", "moved", "on", "q")}
        sk = json.dumps(req, sort_keys=True)
        Q.setdefault(sk, dict(req=req, rec=o, keys=[]))["keys"].append(k)
items = list(Q.values())[: a.limit] if a.limit else list(Q.values())
print(f"不同查詢 {len(Q)}（題 {keys}）；本次跑 {len(items)}", flush=True)


def seq(c):
    return [c.get("gate")] + [(x.get("gate"), x.get("stage")) for x in (c.get("attempts") or [])]


LOGD.mkdir(parents=True, exist_ok=True)
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
res = []
for i, it in enumerate(items):
    req, rec = it["req"], it["rec"]
    dout = LOGD / f"{stamp}_q{i}.json"
    env = dict(os.environ, PP_BBOX_TAG=TAG, ORACLE_PRELOAD=req["scene"], DIAG_OUT=str(dout))
    with open(LOGD / f"{stamp}_q{i}.stderr", "w") as er:
        p = subprocess.Popen([str(WRAP)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=er, text=True, env=env)
        line = p.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"q{i} oracle 未就緒：{line!r}（見 {er.name}）")
        p.stdin.write(json.dumps(req) + "\n"); p.stdin.flush()
        r = json.loads(p.stdout.readline()); p.stdin.close(); rc = p.wait(timeout=120)
    if rc != 0:
        raise RuntimeError(f"q{i} oracle rc={rc}")
    dg = json.loads(dout.read_text())
    s0, s1 = rec["summary"], r["summary"]
    same = (r["graspable"] == rec["graspable"] and s1["cand_outcomes"] == s0["cand_outcomes"] and s1["attempt_gates"] == s0["attempt_gates"]
            and [seq(c) for c in r["candidates"]] == [seq(c) for c in rec["candidates"]])
    n_lift = sum(v for x, v in s0["attempt_gates"].items() if x in ("no_path:cartesian_lift", "no_path:cartesian_lift_max"))
    print(f"q{i} {req['scene']} O{req['target']} 一致={same} 診斷筆數={len(dg['diag'])}/{n_lift} patched={dg['stat']['patched']}", flush=True)
    if not same:
        raise RuntimeError(f"q{i} 重跑結果與原紀錄不同：{s1} vs {s0}")
    if not dg["stat"]["patched"] or len(dg["diag"]) != n_lift:
        raise RuntimeError(f"q{i} 診斷筆數 {len(dg['diag'])} ≠ lift 失敗 {n_lift} 或掛鉤未生效")
    for x in dg["diag"]:
        bad = next((s for s in x["steps"] if s.get("ik") and not s["valid"]), None)
        print("   fraction", round(x["fraction"], 3), "剩", round(x["remaining_m"], 4), "m →",
              (bad["step"], bad["contacts"]) if bad else [(s["step"], s.get("ik"), s.get("valid")) for s in x["steps"]], flush=True)
    res.append(dict(scene=req["scene"], target=req["target"], keys=it["keys"], request=req, consistent=same, diag_file=str(dout), diag=dg["diag"]))
if not a.limit:
    OUT.write_text(json.dumps(dict(script=str(Path(__file__).resolve()), spec="SPEC_blocker_feedback_stats.md §2-B（重跑）", built=datetime.datetime.now().isoformat(timespec="seconds"),
                                   root=ROOT, tag=TAG, wrapper=str(WRAP), n_queries=len(items), results=res), ensure_ascii=False, indent=1))
    print("寫出", OUT)
