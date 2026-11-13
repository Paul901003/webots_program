#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_sp_v3_vg3.py — vg2 再改三處（使用者 2026-11-11「每輪重開 最多輸出三個動作 回饋格式改成Verigraph 其他照舊」「照建議」；vg/vg2 不改）。
依據：daniekpo/verigraph prompts/planning/iterative_plan_prompt_v3.txt、scripts/eval_iterative_planning.py（run_task_iterative）、config.yaml
  （num_steps_per_call 3、error_threshold 5）。
  1. 每次最多 3 個 pick/place（done() 不計，同 VeriGraph 停止符號不算動作）：HEADER 末加 MAX_LINE；回應超過 3 個只取前 3 個執行；
     done() 只有在 ≤3 個動作之後才算進本輪。
  2. 回饋改 VeriGraph 的 JSON（eval_iterative_planning.run_task_iterative 的 feedback 欄位）：instruction（取代 goal_graph_relations；
     我們的任務為自然語言指令）、current_graph_relations（"obj, on, support" 字串，同 get_graph_relations）、last_provided_steps、
     failed_at_step、failure_reason（我們的失敗原因句；VeriGraph 為錯誤代碼，我們有幾何失敗、無對應代碼）、executed_so_far。
     每輪重開（使用者決定），只放最新一次回饋，題目段為 "Simulator feedback: <JSON>"；第 1 輪無回饋段。原 LLM³ trace 與 vg 的
     Current Scene Graph／Executed so far／CONT_LINE 都拿掉。HEADER 的 LLM³ 句 "You will be given the trace of generated plans that lead to failure."
     改為 FEEDBACK_SENT（trace 已不存在）。
  3. 停止（VeriGraph error_threshold）：失敗的回合錯誤計數＋1、成功（本輪動作全部執行）歸零；達成目標即結束；連續錯誤 5 次停止；
     另加總呼叫上限 20（VeriGraph 無，防無窮迴圈；我們的選擇）。done() 後目標未達成＝失敗回合（failed_at_step="done()"，
     failure_reason＝"the task is not completed: <a> is not ontop_of <b>"，同 v3 (Task: …) 內容），並從該狀態繼續（照舊）。
  保留已執行：本輪全部成功 → 全部保留（可能手上拿著物體進下一輪，VeriGraph 的 3 步視窗本來就會切在中間）；本輪失敗 → 只保留到本輪最後一個
  完成的 place（vg2 規則），本輪未配對的 pick 不算。
  範例改為照新格式切開（動作內容不變）：第 1 段回饋＝原範例的失敗計畫回饋；Planner 3 個動作（pick tuna、place tuna table、pick wood）
  → 成功回饋 → Planner [place wood→tuna, done] → Plan Verified。第二段 chain_of_thought 為我寫的模板句（同原範例句型）。
其餘（v3 HEADER 其他文字、名稱 id、JSON 輸出、自然語言指令、遠端 LLaVA、加速版檢查器）同 vg2。
"""
import argparse
import datetime
import json
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava_sp_v3_vg2 as V2               # noqa: E402  (header / advance / SN_str / trunc / 共用模組)
from plan_llava_sp_v3_vg2 import PL, PC, G17, G12, SN, LC, EX_SCENE, EX_INSTR, EX_GOAL, MAX_NEW, GEN_KW  # noqa: E402
from transformers import AutoProcessor          # noqa: E402

K = 3
ERR_T = 5
MAX_CALLS = 20
TRACE_SENT = " You will be given the trace of generated plans that lead to failure."
FEEDBACK_SENT = " You will be given the simulator feedback on the actions executed so far."
MAX_LINE = ("Each response contains at most 3 actions besides done(); the simulator executes them on the current scene and reports back. "
            "Output done() when the task is complete.")


def header():
    h = V2.header()
    if h.count(TRACE_SENT) != 1:
        raise RuntimeError("HEADER trace 句不是恰 1 次")
    return h.replace(TRACE_SENT, FEEDBACK_SENT) + "\n" + MAX_LINE


def window(plan):
    """取前 K 個 pick/place；done() 只在其前 ≤K 個動作時納入。非 list 原樣（交給檢查器報格式錯誤）。"""
    if not isinstance(plan, list):
        return plan
    out, n = [], 0
    for st in plan:
        if isinstance(st, dict) and st.get("action") == "done":
            out.append(st); break
        if n == K:
            break
        out.append(st); n += 1
    return out


def relations(on, idl):
    return [f"{idl[x]}, on, {idl[y]}" for x, y in sorted(on)]


def s_str(st, idl):
    return SN.o2n(V2.SN_str(st), idl) if isinstance(st, dict) else str(st)


def build_example(proc, home):
    sg, s0 = PC.load(PL.SG_ROOT / EX_SCENE / "scene_graph.json", home)
    idl = SN.ids(sg); N = len(idl)
    nmz = lambda plan: [{k: (SN.o2n(v, idl) if k in ("target", "destination") and v != "table" else v) for k, v in st.items()} for st in plan]
    fail, good = nmz(G17.EX3_FAIL), nmz(G17.EX3_PLAN)
    w1, w2 = good[:3], good[3:]
    if [s["action"] for s in w2] != ["place", "done"]:
        raise RuntimeError("範例切段非預期")

    def no_oracle(*a, **k):
        raise AssertionError("範例失敗計畫應在符號層被擋")
    cf = SN.sp_check(fail, sg, s0, [EX_GOAL], no_oracle, PC)
    if cf["executable"]:
        raise RuntimeError("範例失敗計畫竟可執行")
    orc = PC.Oracle(proc, EX_SCENE, N)
    cg = SN.sp_check(good, sg, s0, [EX_GOAL], orc, PC)
    if not (cg["executable"] and cg["correct"]):
        raise RuntimeError("範例正確計畫未通過")
    st1 = V2.advance(s0, SN.plan_to_o(w1, idl)[0], 3, orc, N)
    reason = cf["check_o"]["feedback"].split("(Failed because ", 1)[1].split(")", 1)[0]
    fb1 = dict(instruction=EX_INSTR, current_graph_relations=relations(s0[1], idl), last_provided_steps=[s_str(s, SN.ids(sg)) for s in SN.plan_to_o(fail, idl)[0]],
               failed_at_step=s_str(SN.plan_to_o(fail, idl)[0][0], idl), failure_reason=SN.o2n(reason, idl), executed_so_far=[])
    ex_w1 = [s_str(s, idl) for s in SN.plan_to_o(w1, idl)[0]]
    fb2 = dict(instruction=EX_INSTR, current_graph_relations=relations(st1[1], idl), last_provided_steps=ex_w1,
               failed_at_step=None, failure_reason=None, executed_so_far=ex_w1)
    ex12, _, _ = G17.build_examples()
    reasoning = json.loads(ex12[0].split("\n")[4][len("Planner: "):])["reasoning"]
    p1 = {"chain_of_thought": SN.o2n(G17.EX3_COT, idl).replace(" -> then pick wood_block and place it on tuna_fish_can -> wood_block is ontop_of tuna_fish_can -> done",
                                                                " -> then pick wood_block"), "reasoning": reasoning, "plan": w1}
    p2 = {"chain_of_thought": "the gripper holds wood_block -> place wood_block on tuna_fish_can -> wood_block is ontop_of tuna_fish_can -> done",
          "reasoning": reasoning, "plan": w2}
    if p1["chain_of_thought"] == SN.o2n(G17.EX3_COT, idl):
        raise RuntimeError("範例第一段 chain_of_thought 未截短")
    ex = "\n".join([f"Instruction: {EX_INSTR}", f"3D Scene Graph: {SN.sg_text(sg)}", "Simulator feedback: " + json.dumps(fb1),
                    "Planner: " + json.dumps(p1), "Simulator feedback: " + json.dumps(fb2),
                    "Planner: " + json.dumps(p2), "Scene Graph Simulator: Plan Verified"])
    return ex, dict(example_correct_check={k: v for k, v in cg.items() if k != "check_o"})


def prompt_body(hdr, ex, instr, sgt, fb):
    body = hdr + "\n\nExample 1:\n" + ex + f"\n\nInstruction: {instr}\n3D Scene Graph: {sgt}"
    return body if fb is None else body + "\nSimulator feedback: " + json.dumps(fb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--only-failed-from")
    ap.add_argument("--types", nargs="+")
    ap.add_argument("--per-type", type=int)
    ap.add_argument("--scenes", nargs="+")
    ap.add_argument("--skip-done", action="store_true")
    a = ap.parse_args()
    T = json.loads((REPO / a.tasks).read_text()); recs_in = T["records"]
    if a.types:
        recs_in = [t for t in recs_in if t["type"] in a.types]
    if a.per_type:
        c = Counter(); keep = []
        for t in recs_in:
            if c[t["type"]] < a.per_type:
                c[t["type"]] += 1; keep.append(t)
        recs_in = keep
    if a.only_failed_from:
        fail = {(x["scene"], x["a"], x["b"], x["type"]) for f in (REPO / "data" / "eval" / a.only_failed_from).glob("*/plans.json")
                for x in json.loads(f.read_text())["tasks"] if not x["correct"]}
        recs_in = [t for t in recs_in if (t["scene"], t["a"], t["b"], t["type"]) in fail]
        if len(recs_in) != len(fail):
            raise RuntimeError(f"失敗題對不上：{len(recs_in)} vs {len(fail)}")
    if a.scenes:
        recs_in = [t for t in recs_in if t["scene"] in set(a.scenes)]
    by_scene = OrderedDict()
    for t in recs_in:
        if t["scene"] == EX_SCENE:
            raise ValueError(f"{t['scene']} 是範例場景")
        by_scene.setdefault(t["scene"], []).append(t)
    out_root = REPO / "data" / "eval" / a.out_root
    hdr = header()
    tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
    env = LC.info()
    if env["model"] != PL.MODEL or env["quant"] != "bnb 4bit nf4, compute fp16":
        raise RuntimeError(f"遠端設定不符：{env}")
    proc = PC.OracleProc()
    try:
        home = proc.ask(cmd="home")["q"]
        ex, ex_meta = build_example(proc, home)
        print(f"共 {len(recs_in)} 題、{len(by_scene)} 場景；範例檢查通過", flush=True)
        for sc, ts in by_scene.items():
            if (out_root / sc).exists():
                if a.skip_done:
                    continue
                raise FileExistsError(out_root / sc)
            sg, s0 = PC.load(PL.SG_ROOT / sc / "scene_graph.json", home)
            idl = SN.ids(sg); sgt = SN.sg_text(sg); N = len(idl); recs = []
            for t in ts:
                goals = [tuple(g) for g in t.get("goals", [(t["a"], t["b"])])]
                T0 = time.perf_counter(); rounds = []; orc = PC.Oracle(proc, sc, N)
                state, executed, fb, err, correct = s0, [], None, 0, False
                for r in range(MAX_CALLS):
                    text = PL.chat([("user", prompt_body(hdr, ex, t["instruction"], sgt, fb))])
                    Lt = len(tok(text, add_special_tokens=True)["input_ids"])
                    if Lt + MAX_NEW > PL.CTX_LIMIT:
                        raise ValueError(f"{sc} round {r + 1}: prompt {Lt} + {MAX_NEW} > {PL.CTX_LIMIT}")
                    Tg = time.perf_counter(); g = LC.generate(text, MAX_NEW); t_gen = time.perf_counter() - Tg
                    if g["prompt_tokens"] != Lt:
                        raise RuntimeError(f"遠端 prompt_tokens {g['prompt_tokens']} != 本機 {Lt}")
                    raw = g["raw"]
                    plan, lenient_used = G12.parse_lenient(raw)
                    w = window(plan)
                    has_done = isinstance(w, list) and bool(w) and isinstance(w[-1], dict) and w[-1].get("action") == "done"
                    w_chk = w if (has_done or not isinstance(w, list)) else w + [{"action": "done"}]   # 無 done 的視窗：補 done 只為逐步執行，不判目標
                    Tc = time.perf_counter(); ck = SN.sp_check(w_chk, sg, state, goals, orc, PC); t_check = time.perf_counter() - Tc
                    co = ck["check_o"]; plan_o = SN.plan_to_o(w_chk, idl)[0] if isinstance(w_chk, list) else []
                    last_steps = [s_str(s, idl) for s in plan_o if not (isinstance(s, dict) and s.get("action") == "done" and not has_done)]
                    if ck["executable"]:
                        n_ok = len(plan_o) - 1
                        ok_round = (not has_done) or ck["correct"]
                        failed_at, reason = (None, None) if ok_round else ("done()", "the task is not completed: " + "; ".join(
                            f"{idl[x]} is not ontop_of {idl[y]}" for x, y in goals if (x, y) not in SN.final_on(plan_o, state[1])))
                    else:
                        n_ok = co["fail_step"] if co["fail_kind"] in ("symbolic", "geo", "geo_place") else 0
                        n_ok = max([k + 1 for k in range(n_ok) if plan_o[k]["action"] == "place"], default=0)   # 失敗輪：只保留到最後一個完成的 place
                        ok_round = False
                        fs = co["fail_step"]
                        failed_at = s_str(plan_o[fs], idl) if (fs is not None and fs < len(plan_o) and co["fail_kind"] in ("symbolic", "geo", "geo_place")) else None
                        fbo = SN.o2n(co["feedback"], idl) if co["feedback"] else ""
                        reason = fbo.split("(Failed because ", 1)[1].rsplit(")", 1)[0].split("), ")[0] if "(Failed because " in fbo else (ck["feedback"] or fbo)
                    if n_ok:
                        state = V2.advance(state, plan_o, n_ok, orc, N)
                        executed += [s_str(s, idl) for s in plan_o[:n_ok]]
                    correct = bool(ck["correct"] and has_done)
                    err = 0 if ok_round else err + 1
                    fb = dict(instruction=t["instruction"], current_graph_relations=relations(state[1], idl), last_provided_steps=last_steps,
                              failed_at_step=failed_at, failure_reason=reason, executed_so_far=list(executed))
                    rounds.append(dict(lenient_json_used=lenient_used, prompt_tokens=Lt, out_tokens=g["out_tokens"], raw=raw, plan=plan, window=w,
                                       has_done=has_done, ok_round=ok_round, correct=correct, err_count=err, feedback_out=fb,
                                       check_o=G17.strip_traj(co), t_gen=t_gen, t_check=t_check))
                    print(f"{sc} [{t.get('type')}] r{r + 1} 視窗={json.dumps(last_steps)} done={has_done} ok={ok_round} 正確={correct} err={err} "
                          f"fail={failed_at} {reason}", flush=True)
                    if correct or err >= ERR_T:
                        break
                recs.append(dict(t, goals=[list(x) for x in goals], correct=correct, n_rounds=len(rounds), executed_final=executed,
                                 stop=("correct" if correct else f"err>={ERR_T}" if err >= ERR_T else f"max_calls {MAX_CALLS}"),
                                 rounds=rounds, oracle_llm=orc.log, t_total=time.perf_counter() - T0))
                print(f"{sc} [{t.get('type')}] {t['instruction']} → 正確={correct}；{recs[-1]['stop']}；呼叫 {len(rounds)} 次；{recs[-1]['t_total']:.1f} s", flush=True)
            (out_root / sc).mkdir(parents=True)
            (out_root / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_llava_sp_v3_vg3.py", built=datetime.datetime.now().isoformat(timespec="seconds"), args=vars(a),
                model=PL.MODEL, env=env, remote_host="$LLM_HOST（SSH 通道，受限金鑰 llava_tunnel）", decode=json.dumps(GEN_KW),
                header=hdr, example=ex, **ex_meta, k=K, error_threshold=ERR_T, max_calls=MAX_CALLS,
                scene_graph_text=sgt, ids=idl, tasks_file=a.tasks, tasks_meta=T["build_meta"], home_deg=home,
                checker="llm_label/plan_check_g17s_fast.py（加速版 oracle；經 sp_names.sp_check）",
                limits="疊得穩不穩不檢查；不在 Webots 執行；正確性由檢查器自動判定")), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
