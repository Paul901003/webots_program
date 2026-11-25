#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_g17s_noenv_retry.py — 同 plan_llava_g17s_noenv.py，唯一差別：第 2 輪起（trace 非空）在 trace 最後一筆後加一行 NODUP_LINE
（使用者 2026-11-11「只有出錯才需要說不可重複吧？」「是」；HEADER 版 plan_llava_g17s_noenv_nodup.py 連第 1 輪都改到，保留不覆蓋）。
第 1 輪 prompt 與 noenv 逐字相同 → greedy 下第 1 輪輸出必須與 noenv 結果逐字相同；每題斷言，不同則 raise。LLM³ 無此規定（結果須註明）。
以下為 noenv 原說明：
plan_llava_g17s_noenv.py — 同 plan_llava_g17s.py，唯一差別：輸出格式拿掉 environment_before / environment_after（使用者 2026-11-11「拿掉」）。
起因：g17s 正式跑 N5/N6 有 179 輪模型在重抄場景圖（environment_before）時於 left/right 後輸出 <|eot_id|>，整段 JSON 不合法、plan 被丟
  （診斷 llm_label/experiments/remote_llava_20261110/diag_*.py）；這兩欄位檢查器從不讀（g9 起僅作診斷，Wake et al. 2023）。
改法（只動 prompt 這兩處，斷言原文先與試跑 3 逐字相同）：
  a. HEADER 的 Output Response Format 刪 "environment_before"/"environment_after" 兩行（plan 行改以 "]}" 結尾）。
  b. 3 個範例 Planner 行的 JSON 刪這兩個 key（其餘 key 與順序不變；斷言 json.dumps 可逐字重現原 JSON）。
其餘（題目、場景圖、trace、檢查器、oracle、解析、遠端生成、max_new 800、greedy）同 g17s。
以下為 g17s 原說明：
plan_llava_g17s.py — T2 分層抽題 190 題的 LLM 規劃（使用者 2026-11-10；plan_llava_g17.py 不改）。
與試跑 3（plan_llava_g17 --example-t2 --lenient-json）相同：HEADER、3 個範例、sg_json（世界座標前後左右）、prompt_body、trace（最多 5 筆）、
最多 6 輪、lenient JSON、greedy、max_new 800、8B LLaVA 4bit nf4。不同處：
  1. 題目：data/eval/llm_label_tasks_t2_stkb_strat_k10/tasks.json 中 feasible 的 190 題（每格 10 題，依格、rank 順序）。
  2. 場景圖：data/eval/llm_label_sg_stkb_world（測試場景與範例場景 stkb3_scene0021 都讀這裡；PL.SG_ROOT 改指此處）。
     開跑前斷言：範例文字與試跑 3 build_meta.examples 逐字相同。
  3. 檢查器：plan_check_g17s（g17 規則；oracle＝exec/grasp_oracle_g17h_lazy_mm2_sgw.py＝篩題同一套；放置姿態 IK 解全撞手臂/桌面 → no IK 句）。
  4. 參考解不重跑（使用者 2026-11-10「不重跑」）：每題附篩題時的 ref_check（來源記在 ref_check_source）。
  5. 生成在遠端（使用者 2026-11-10）：llm_label/remote/llava_client → SSH 通道 → <5090_IP> RTX 5090 llava_server.py
     （torch 2.7.1+cu128；transformers/bitsandbytes 版本同本機；模型 snapshot b041c0d0…，權重 blob 雜湊同本機）。
     本機 tokenizer 先算 prompt token 數做 CTX 檢查，並斷言＝遠端回傳值。
輸出：data/eval/<out-root>/<scene>/plans.json（已存在則 raise；--skip-done 則跳過已完成場景）。
用法：ROS_DOMAIN_ID=59 llm_label/plan_llava_g17s_noenv_retry.py --out-root llm_label_plan_t2_stkb_strat_k10_8b_noenv_retry [--limit N] [--skip-done]
"""
import argparse
import datetime
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(REPO / "llm_label" / "remote"))
import plan_llava as PL                       # noqa: E402
PL.SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"
import plan_check_g17s as PC                  # noqa: E402  (import 即替換 place_feedback)
import plan_llava_g17 as G17                  # noqa: E402
import plan_llava_g8 as G8                    # noqa: E402
import plan_llava_g12 as G12                  # noqa: E402
import plan_llava_geo as PG                   # noqa: E402
import llava_client as LC                     # noqa: E402
from transformers import AutoProcessor        # noqa: E402

TASKS = REPO / "data" / "eval" / "llm_label_tasks_t2_stkb_strat_k10" / "tasks.json"
NOENV = REPO / "data" / "eval" / "llm_label_plan_t2_stkb_strat_k10_8b_noenv"
NODUP_LINE = "Never output a plan that already appears in the trace; change the plan according to the failure reasons."
PILOT3 = REPO / "data" / "eval" / "llm_label_plan_stkb_g17_8b_pilot3" / "stkb3_scene0006" / "plans.json"
MAX_NEW = G17.MAX_NEW
GEN_KW = dict(max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0)
HDR_OLD = (', ...],\n "environment_before": the state of the scene graph before executing the plan,\n'
           ' "environment_after": the state of the scene graph after executing the plan}\n')
HDR_NEW = ', ...]}\n'


def strip_env_header(h):
    if h.count(HDR_OLD) != 1:
        raise RuntimeError("HEADER 找不到 environment 兩行")
    return h.replace(HDR_OLD, HDR_NEW)


def strip_env_example(e):
    i = e.index("Planner: ") + len("Planner: ")
    obj, n = json.JSONDecoder().raw_decode(e[i:])
    if json.dumps(obj) != e[i:i + n] or list(obj)[-2:] != ["environment_before", "environment_after"]:
        raise RuntimeError("範例 Planner JSON 無法逐字重現或欄位順序不符")
    del obj["environment_before"], obj["environment_after"]
    return e[:i] + json.dumps(obj) + e[i + n:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--limit", type=int, help="只跑前 N 題（試跑）")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--scenes", nargs="+", help="只跑這些場景（先跑舊版有問題的場景用；其餘題目照原順序）")
    a = ap.parse_args()
    out_root = REPO / "data" / "eval" / a.out_root
    T = json.loads(TASKS.read_text())
    feas = [t for t in T["records"] if t["feasible"]]
    if len(feas) != 190:
        raise RuntimeError(f"可行題 {len(feas)} != 190")
    feas = feas[:a.limit] if a.limit else feas
    if a.scenes:
        miss = set(a.scenes) - {t["scene"] for t in feas}
        if miss:
            raise ValueError(f"不在 190 題中：{sorted(miss)}")
        feas = [t for t in feas if t["scene"] in set(a.scenes)]
    by_scene = OrderedDict()
    for t in feas:
        if t["scene"] == PG.EX_UNDER:
            raise ValueError(f"{t['scene']} 是範例場景")
        by_scene.setdefault(t["scene"], []).append(t)
    tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
    remote = LC.info()
    if remote["model"] != PL.MODEL or remote["quant"] != "bnb 4bit nf4, compute fp16":
        raise RuntimeError(f"遠端設定不符：{remote}")
    ex, ex_src, ex12 = G17.build_examples()
    ex = ex + [G17.build_example3(ex)]
    p3 = json.loads(PILOT3.read_text())["build_meta"]
    if ex != p3["examples"] or G17.HEADER != p3["header"]:
        raise RuntimeError("範例或 HEADER 與試跑 3 不同")
    ex = [strip_env_example(e) for e in ex]
    G17.HEADER = strip_env_header(G17.HEADER)
    if "environment" in G17.HEADER or any("environment" in e for e in ex):
        raise RuntimeError("仍含 environment")
    proc = PC.OracleProc()
    try:
        home = proc.ask(cmd="home")["q"]
        sgx, sx = PC.load(PL.SG_ROOT / PG.EX_UNDER / "scene_graph.json", home)
        ex3_check = G17.strip_traj(PC.check(G17.EX3_PLAN, sgx, sx, G17.EX3_TASK, PC.Oracle(proc, PG.EX_UNDER, len(sgx["nodes"]))))
        if not ex3_check["feasible"]:
            raise RuntimeError(f"範例 3 正確計畫未通過檢查：{ex3_check}")
        for sc, ts in by_scene.items():
            if (out_root / sc).exists():
                if a.skip_done:
                    print(f"{sc} 已完成，跳過", flush=True); continue
                raise FileExistsError(out_root / sc)
            sg, s0 = PC.load(PL.SG_ROOT / sc / "scene_graph.json", home)
            if sg["build_meta"]["script"] != "llm_label/build_sg_stkb_world.py":
                raise RuntimeError(f"{sc} 場景圖來源不符")
            N = len(sg["nodes"]); recs = []
            for t in ts:
                T0 = time.perf_counter(); goal = (t["a"], t["b"]); fbs, rounds = [], []
                orc = PC.Oracle(proc, sc, N)
                for r in range(PL.MAX_ROUNDS):
                    body = G17.prompt_body(ex, t["instruction"], sg, fbs)
                    text = PL.chat([("user", body + "\n" + NODUP_LINE if fbs else body)])
                    Lt = int(tok(text, return_tensors="pt", add_special_tokens=True)["input_ids"].shape[1])
                    if Lt + MAX_NEW > PL.CTX_LIMIT:
                        raise ValueError(f"{sc} task {goal} round {r + 1}: prompt {Lt} + {MAX_NEW} > {PL.CTX_LIMIT}")
                    Tg = time.perf_counter(); g = LC.generate(text, MAX_NEW); t_gen = time.perf_counter() - Tg
                    if g["prompt_tokens"] != Lt:
                        raise RuntimeError(f"遠端 prompt_tokens {g['prompt_tokens']} != 本機 {Lt}")
                    raw, n_out = g["raw"], g["out_tokens"]
                    if r == 0:
                        ref = [x for x in json.loads((NOENV / sc / "plans.json").read_text())["tasks"] if (x["a"], x["b"]) == goal]
                        if len(ref) != 1 or ref[0]["rounds"][0]["raw"] != raw:
                            raise RuntimeError(f"{sc} {goal} 第 1 輪輸出與 noenv 不同")
                    plan, lenient_used = G12.parse_lenient(raw)
                    Tc = time.perf_counter(); ck = PC.check(plan, sg, s0, goal, orc); t_check = time.perf_counter() - Tc
                    rounds.append(dict(lenient_json_used=lenient_used, prompt_tokens=Lt, out_tokens=n_out, hit_max_new=n_out >= MAX_NEW,
                                       trace_in=list(fbs[-G8.TRACE_SIZE:]), raw=raw, plan=plan,
                                       check=ck if ck["feasible"] else G17.strip_traj(ck), t_gen=t_gen, t_check=t_check))
                    print(f"{sc} O{t['a']}→O{t['b']} [{t['cell']}] r{r + 1} tok={Lt} out={n_out} feasible={ck['feasible']} "
                          f"kind={ck['fail_kind']} plan={json.dumps(plan)} fb={ck['feedback']} (gen {t_gen:.1f}s check {t_check:.1f}s)", flush=True)
                    if ck["feasible"]:
                        break
                    fbs.append(ck["feedback"])
                last = rounds[-1]["check"]
                keep = ("scene", "a", "b", "name_a", "name_b", "condition", "n_obj", "instruction", "ref_plan", "key", "cell", "rank")
                recs.append(dict({k: t[k] for k in keep}, result="規劃成功" if last["feasible"] else "規劃失敗（6 輪皆不可行）",
                                 final_plan=rounds[-1]["plan"], final_feedback=last["feedback"], first_feasible=rounds[0]["check"]["feasible"],
                                 feasible=last["feasible"], n_rounds=len(rounds), rounds=rounds, oracle_llm=orc.log,
                                 ref_check=t["ref_check"], ref_check_source=str(TASKS.relative_to(REPO)), t_total=time.perf_counter() - T0))
                print(f"{sc} O{t['a']}→O{t['b']}：{recs[-1]['result']}；生成 {len(rounds)} 次；{recs[-1]['t_total']:.1f} s", flush=True)
            (out_root / sc).mkdir(parents=True)
            (out_root / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_llava_g17s_noenv_retry.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                lenient_json=True, model=PL.MODEL, remote=remote, remote_host="<5090_IP>（SSH 通道，受限金鑰 llava_tunnel）",
                chat="plan_llava.chat（Llama-3）", decode=json.dumps(GEN_KW), text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT,
                prompt_basis="試跑 3（plan_llava_g17 --example-t2；範例與 HEADER 先斷言逐字相同）再拿掉 environment_before/after（HEADER 兩行＋範例兩 key）；第 2 輪起 trace 後加 NODUP_LINE", nodup_line=NODUP_LINE, round1_check="第 1 輪 raw 與 noenv 逐字相同（已斷言）",
                replan_input=f"每輪單一 user 訊息 + LLM³ trace（最多 {G8.TRACE_SIZE} 筆回饋）", header=G17.HEADER, examples=ex,
                examples_source=str(ex_src.relative_to(REPO)), example3_check=ex3_check, dir_thr=G17.DIR_THR,
                scene_graph_text=G17.sg_json(sg), tasks_file=str(TASKS.relative_to(REPO)), tasks_meta=T["build_meta"], home_deg=home,
                checker="llm_label/plan_check_g17s.py", oracle=str(PC.ORACLE.relative_to(REPO)) + "（FCL＋nodup，ROS_DOMAIN_ID=59）",
                scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)), scene_graph_meta=sg.get("build_meta"),
                ref_check="不重跑；用篩題結果（使用者 2026-11-10）",
                limits="疊得穩不穩不檢查；不在 Webots 執行")), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
