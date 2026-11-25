#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_g10.py — g10：同 plan_llava_g9（--base g7 / g8，含 environment_before/after 診斷），唯一變因：符號違規回饋改用 HEADER 用語。

使用者 2026-10-28 確認：
  檢查器改 plan_check_g10（gripper_empty / clear / in_gripper 不再出現；改 "the gripper holds O_h" / "O_z is ontop_of X" / "the gripper holds nothing"）。
  依據：HEADER pick 定義「Only possible if the gripper holds nothing and no object is ontop_of <object>」。
  跟著變：範例 1 的回饋句由 plan_check_g10 對 naive 計畫 [pick(O0), done] 重產並替換（g9a 為 Feedback 行、g9b 為 trace 的 Plan 行；替換前後各核對 1 次）。
  不變：其餘全部同 plan_llava_g9（HEADER、範例其餘文字、environment 欄位與 env_diag、對話/trace 方式、模型/解碼/輪數）。
輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3_g10a（g9a 基底）/ _g10b（g9b 基底）
用法：ROS_DOMAIN_ID=58 llm_label/plan_llava_g10.py --base g7 stkb3_scene0013 [--out-root ...] [--show-prompt]
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g10 as PC                   # noqa: E402
import plan_check_g6 as PC6                   # noqa: E402  (範例 1 舊回饋句)
import plan_llava as PL                       # noqa: E402
import plan_llava_geo as PG                   # noqa: E402
import plan_llava_g7 as G7                    # noqa: E402
import plan_llava_g8 as G8                    # noqa: E402
import plan_llava_g9 as G9                    # noqa: E402  (build_examples：g9 定義，不改)

MAX_NEW = PG.MAX_NEW
TASK_TMPL = PG.TASK_TMPL
FMT_OLD = 'or [{"action": "infeasible"}]}\n'
FMT_NEW = ('or [{"action": "infeasible"}],\n'
           ' "environment_before": the state of the scene graph before executing the plan,\n'
           ' "environment_after": the state of the scene graph after executing the plan}\n')


def header(base):
    h = {"g7": G7.HEADER, "g8": G8.HEADER}[base]
    if h.count(FMT_OLD) != 1:
        raise RuntimeError("HEADER 找不到輸出格式的 plan 行")
    return h.replace(FMT_OLD, FMT_NEW)


def env(sg, on, hand):
    """on：set((a,b)) a 在 b 上；hand：手上物體 id 列表。格式同 G7.sg_json 的 nodes。"""
    return {"nodes": [{"id": f"O{n['id']}", "name": PL.gt_noun(n["name"]),
                       "state": [f"ontop_of(O{b})" for (a, b) in sorted(on) if a == n["id"]]
                                + [f"under(O{a})" for (a, b) in sorted(on) if b == n["id"]]
                                + (["inside_hand"] if n["id"] in hand else [])} for n in sg["nodes"]]}


def literal_sim(plan, sg):
    N = len(sg["nodes"])
    on = {(a, b) for a in range(N) for b in range(N) if sg["on"][a][b]}
    hand = []
    for st in plan:
        x = PC._node(st.get("target"), N) if isinstance(st, dict) else None
        if not isinstance(st, dict) or x is None:
            continue
        if st.get("action") == "pick":
            on = {t for t in on if t[0] != x}
            if x not in hand:
                hand.append(x)
        elif st.get("action") == "place":
            on = {t for t in on if t[0] != x}
            hand = [h for h in hand if h != x]
    return on, hand


def initial(sg):
    N = len(sg["nodes"])
    return env(sg, {(a, b) for a in range(N) for b in range(N) if sg["on"][a][b]}, [])


def add_env(line, sg):
    """'Planner: {...}' → 補 environment_before / after（literal_sim）。核對原字串可逐字重建。"""
    pre, js = line.split(": ", 1)
    d = json.loads(js)
    if pre != "Planner" or json.dumps(d) != js:
        raise ValueError(f"範例 Planner 行無法逐字重建：{line}")
    on, hand = literal_sim(d["plan"], sg)
    d["environment_before"], d["environment_after"] = initial(sg), env(sg, on, hand)
    return "Planner: " + json.dumps(d)


def build_examples(base):
    if base == "g7":
        ex0, ex_src = G7.build_examples()[:2]
    else:
        ex0, ex_src = G8.build_examples()[:2]
    sg, _ = PC.load_sg(PL.SG_ROOT / PG.EX_UNDER / "scene_graph.json")
    if G7.sg_json(sg) != json.dumps(initial(sg), separators=(", ", ": ")):
        raise ValueError("initial() 與 G7.sg_json 不一致")
    ex, n = [], 0
    for e in ex0:
        lines = e.split("\n")
        out = []
        for ln in lines:
            if ln.startswith("Planner: "):
                out.append(add_env(ln, sg)); n += 1
            else:
                out.append(ln)
        ex.append("\n".join(out))
    if n != {"g7": 3, "g8": 2}[base]:
        raise ValueError(f"範例 Planner 行數 {n} 非預期")
    return ex, ex_src, ex0


def raw_obj(raw):
    i = raw.find("{")
    if i < 0:
        return None
    try:
        d, _ = json.JSONDecoder().raw_decode(raw[i:])
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


def _rels(e):
    """env dict → (hand set, ontop set, under set)；格式不合回 None。"""
    if not isinstance(e, dict) or not isinstance(e.get("nodes"), list):
        return None
    hand, ont, und = set(), set(), set()
    for nd in e["nodes"]:
        if not isinstance(nd, dict) or not isinstance(nd.get("state"), list):
            return None
        i = nd.get("id")
        for s in nd["state"]:
            if s == "inside_hand":
                hand.add(i)
            elif isinstance(s, str) and s.startswith("ontop_of("):
                ont.add((i, s[9:-1]))
            elif isinstance(s, str) and s.startswith("under("):
                und.add((i, s[6:-1]))
    return hand, ont, und


def env_diag(raw, plan, sg):
    d = raw_obj(raw)
    if d is None or not isinstance(plan, list):
        return dict(parsed=False)
    on, hand = literal_sim(plan, sg)
    sim = _rels(env(sg, on, hand)); ini = _rels(initial(sg))
    la, lb = _rels(d.get("environment_after")), _rels(d.get("environment_before"))
    acts = [st.get("action") if isinstance(st, dict) else None for st in plan]
    dbl = any(acts[i] == "pick" and acts[i + 1] == "pick" for i in range(len(acts) - 1))
    r = dict(parsed=True, after_ok=la is not None, before_ok=lb is not None, double_pick=dbl,
             sim_hand=sorted(f"O{h}" for h in hand))
    if la is not None:
        r.update(llm_hand=sorted(la[0]), hand_match=la[0] == sim[0], ontop_match=la[1] == sim[1], under_match=la[2] == sim[2],
                 n_hand_llm=len(la[0]))
    if lb is not None:
        r.update(before_match=lb == ini)
    return r


class _NoOracle:
    def __call__(self, *a):
        raise RuntimeError("範例 1 的 naive 計畫不應走到幾何檢查")


def build_examples_g10(base):
    ex0, ex_src, _ = G9.build_examples(base)
    sg, s0 = PC.load_sg(PL.SG_ROOT / PG.EX_UNDER / "scene_graph.json")
    naive = [dict(action="pick", target="O0"), dict(action="done")]
    old, new = PC6.check(naive, sg, s0, 0, _NoOracle())["feedback"], PC.check(naive, sg, s0, 0, _NoOracle())["feedback"]
    if old == new or "violates" in new:
        raise ValueError(f"範例 1 回饋句非預期：{old} → {new}")
    if sum(e.count(old) for e in ex0) != 1:
        raise ValueError("範例中舊回饋句不是恰好 1 次")
    ex = [e.replace(old, new) for e in ex0]
    if sum(e.count(new) for e in ex) != 1:
        raise ValueError("替換後核對失敗")
    return ex, ex_src, ex0, old, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--base", choices=("g7", "g8"), required=True)
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--out-root")
    a = ap.parse_args()
    out_root = REPO / "data" / "eval" / (a.out_root or f"llm_label_plan_stkb3_g10{'a' if a.base == 'g7' else 'b'}")
    for sc in a.scenes:
        if sc == PG.EX_UNDER:
            raise ValueError(f"{sc} 是範例場景，不可當測試題")
        if not (PL.SG_ROOT / sc / "scene_graph.json").is_file():
            raise FileNotFoundError(PL.SG_ROOT / sc / "scene_graph.json")
        if not a.show_prompt and (out_root / sc).exists():
            raise FileExistsError(f"{out_root / sc} 已存在，不覆蓋")
    H = header(a.base)
    ex, ex_src, ex0, fb_old, fb_new = build_examples_g10(a.base)

    def body(task, sg, fbs):
        b = (H + "\n\n" + "\n\n".join(f"Example {k + 1}:\n{e}" for k, e in enumerate(ex))
             + f"\n\nNow solve the new task.\nInstruction: {task}\n3D Scene Graph: {G7.sg_json(sg)}")
        return b if a.base == "g7" else (b + f"\nThe trace is: {G8.trace_text(fbs)}").rstrip("\n")

    print(f"base {a.base}；範例讀自 {ex_src.relative_to(REPO)}；範例 1 回饋 g9 → g10：{fb_old} → {fb_new}", flush=True)
    if a.show_prompt:
        for sc in a.scenes:
            sg, _ = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            for n in sg["nodes"]:
                task = TASK_TMPL.format(i=n["id"], noun=PL.gt_noun(n["name"]))
                print(f"===== {sc} O{n['id']} 第一輪 prompt（chat 包裝後）=====\n{PL.chat([('user', body(task, sg, []))])}"
                      f"\n===== end =====", flush=True)
        return
    proc = PC.OracleProc()
    try:
        t0 = time.perf_counter()
        hp = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True)
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            PL.MODEL, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
        tok = hp.tokenizer
        t_model_load = time.perf_counter() - t0
        for sc in a.scenes:
            sg, s0 = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            recs = []
            for n in sg["nodes"]:
                t = n["id"]; T0 = time.perf_counter()
                task = TASK_TMPL.format(i=t, noun=PL.gt_noun(n["name"]))
                turns, fbs, rounds = [("user", body(task, sg, []))], [], []
                orc = PC.Oracle(proc, sc)
                for r in range(PL.MAX_ROUNDS):
                    msgs = turns if a.base == "g7" else [("user", body(task, sg, fbs))]
                    inp = tok(PL.chat(msgs), return_tensors="pt").to("cuda:0")
                    Lt = int(inp["input_ids"].shape[1])
                    if Lt + MAX_NEW > PL.CTX_LIMIT:
                        raise ValueError(f"{sc} O{t} round {r + 1}: prompt {Lt} + {MAX_NEW} > {PL.CTX_LIMIT}")
                    Tg = time.perf_counter()
                    with torch.inference_mode():
                        g = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
                    t_gen = time.perf_counter() - Tg
                    n_out = int(g.shape[1] - Lt)
                    raw = tok.decode(g[0, Lt:], skip_special_tokens=True).strip()
                    plan = PL.parse(raw)
                    Tc = time.perf_counter()
                    ck = PC.check(plan, sg, s0, t, orc)
                    t_check = time.perf_counter() - Tc
                    dg = env_diag(raw, plan, sg)
                    rounds.append(dict(prompt_tokens=Lt, out_tokens=n_out, hit_max_new=n_out >= MAX_NEW, trace_in=list(fbs[-G8.TRACE_SIZE:]),
                                       raw=raw, plan=plan, check=ck, env_diag=dg, t_gen=t_gen, t_check=t_check))
                    print(f"{sc} O{t} r{r + 1} tok={Lt} out={n_out} feasible={ck['feasible']} kind={ck['fail_kind']} "
                          f"plan={json.dumps(plan)} diag={json.dumps(dg)} fb={ck['feedback']}", flush=True)
                    if ck["feasible"] or ck["infeasible_declared"]:
                        break
                    turns += [("assistant", raw), ("user", f"Scene Graph Simulator (Feedback): \"{ck['feedback']}\"")]
                    fbs.append(ck["feedback"])
                last = rounds[-1]["check"]
                result = "規劃成功" if last["feasible"] else ("LLM 回答無法完成" if last["infeasible_declared"] else "規劃失敗（6 輪皆不可行）")
                recs.append(dict(target=t, gt_name=n["name"], task=task, result=result, final_plan=rounds[-1]["plan"],
                                 final_feedback=last["feedback"], first_feasible=rounds[0]["check"]["feasible"],
                                 feasible=last["feasible"], infeasible_declared=last["infeasible_declared"],
                                 n_rounds=len(rounds), rounds=rounds, oracle_llm=orc.log, n_checks_llm=orc.n_checks(),
                                 t_total=time.perf_counter() - T0))
                print(f"{sc} O{t}：{result}；生成 {len(rounds)} 次；t_total {recs[-1]['t_total']:.1f} s", flush=True)
            (out_root / sc).mkdir(parents=True)
            (out_root / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_llava_g10.py", base=a.base, built=datetime.datetime.now().isoformat(timespec="seconds"),
                model=PL.MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"greedy, max_new_tokens={MAX_NEW}",
                text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT,
                prompt_basis=f"g9{'a' if a.base == 'g7' else 'b'}（plan_llava_g9 --base {a.base}, commit 2fedd60）；唯一變因：符號違規回饋改用 HEADER 用語（plan_check_g10，使用者 2026-10-28）",
                replan_input="g7: 對話累加 assistant 原文 + user 回饋" if a.base == "g7" else f"g8: 每輪單一 user 訊息 + LLM³ trace（最多 {G8.TRACE_SIZE} 筆回饋）",
                header=H, task_template=TASK_TMPL, examples=ex, examples_g9=ex0, example1_feedback=fb_new, example1_feedback_g9=fb_old, examples_source=str(ex_src.relative_to(REPO)),
                scene_graph_text=G7.sg_json(sg), checker="llm_label/plan_check_g10.py",
                env_diag="只記錄不回饋；literal_sim 忽略前置條件照字面套效果（見 docstring）",
                oracle="llm_label/exec/grasp_oracle_llm3.py（grasp_llm3：⓪ 太寬/可夾高度 → ① IK → ② 終點碰撞 → ③ RRTConnect 10 s×10 + 笛卡兒）",
                t_model_load=t_model_load, timing="time.perf_counter 秒；t_check 含 oracle/MoveIt",
                scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)), scene_graph_meta=sg.get("build_meta"),
                limits="place 後物體自 MoveIt 場景移除；每次 pick 的 RRT 從 HOME 起；不在 Webots 執行",
                transformers=__import__("transformers").__version__)), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
