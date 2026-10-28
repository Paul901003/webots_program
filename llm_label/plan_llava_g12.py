#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_g12.py — g12：同 plan_llava_g11，改兩處（使用者 2026-10-28 確認）：
  1. 空位規則改「工作空間球內、離其他物體最遠」（exec/grasp_oracle_g12.py；自訂，論文無）。檢查器沿用 plan_check_g11（OracleProc 傳 g12 oracle 路徑）。
  2. 恢復 under（偏離論文，使用者決定保留）：場景圖、HEADER 定義行（接在 ontop_of 之後）、範例場景圖、environment 欄位與診斷皆含 under。
  其餘同 g11（no_ik 回饋、too_wide/可夾高度原因、自動放下、放下可再拿、無 infeasible、每輪新開 + trace）。
輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3_g12/<scene>/plans.json（--out-root 可改）
用法：ROS_DOMAIN_ID=58 llm_label/plan_llava_g12.py stkb3_scene0013 [--out-root llm_label_plan_stkb4_g12] [--show-prompt]
"""
import argparse
import datetime
import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g11 as PC                   # noqa: E402
import plan_llava as PL                       # noqa: E402
import plan_llava_geo as PG                   # noqa: E402
import plan_llava_g7 as G7                    # noqa: E402  (sg_json：含 under)
import plan_llava_g8 as G8                    # noqa: E402  (trace_text / TRACE_SIZE)
import plan_llava_g9 as G9                    # noqa: E402  (raw_obj)
import plan_llava_g11 as G11                  # noqa: E402  (HEADER / literal_sim / _grab / build_examples：g11 定義，不改)

MAX_NEW = PG.MAX_NEW
TASK_TMPL = PG.TASK_TMPL
ORACLE = REPO / "llm_label" / "exec" / "grasp_oracle_g12.py"
ONTOP_DEF = "ontop_of(<object>): Object is located on <object>\n"
UNDER_DEF = "under(<object>): Object is located under <object>\n"
if G11.HEADER.count(ONTOP_DEF) != 1 or UNDER_DEF in G11.HEADER:
    raise RuntimeError("g11 HEADER 結構非預期")
HEADER = G11.HEADER.replace(ONTOP_DEF, ONTOP_DEF + UNDER_DEF)
literal_sim, _grab = G11.literal_sim, G11._grab


def env(sg, on, hand):
    return {"nodes": [{"id": f"O{n['id']}", "name": PL.gt_noun(n["name"]),
                       "state": [f"ontop_of(O{b})" for (a, b) in sorted(on) if a == n["id"]]
                                + [f"under(O{a})" for (a, b) in sorted(on) if b == n["id"]]
                                + (["inside_hand"] if n["id"] in hand else [])} for n in sg["nodes"]]}


def initial(sg):
    N = len(sg["nodes"])
    return env(sg, {(a, b) for a in range(N) for b in range(N) if sg["on"][a][b]}, [])


def _rels(e):
    if not isinstance(e, dict) or not isinstance(e.get("nodes"), list):
        return None
    hand, ont, und = set(), set(), set()
    for nd in e["nodes"]:
        if not isinstance(nd, dict) or not isinstance(nd.get("state"), list):
            return None
        for s in nd["state"]:
            if s == "inside_hand":
                hand.add(nd.get("id"))
            elif isinstance(s, str) and s.startswith("ontop_of("):
                ont.add((nd.get("id"), s[9:-1]))
            elif isinstance(s, str) and s.startswith("under("):
                und.add((nd.get("id"), s[6:-1]))
    return hand, ont, und


TRAIL_COMMA = re.compile(r",\s*([}\]])")


def parse_lenient(raw):
    """先同 PL.parse；失敗時才把第一個 "{" 到最後一個 "}" 之間、"}" 或 "]" 前多出的逗號去掉再解析
    （使用者 2026-10-29：Qwen 常在 environment_after 後多一個逗號）。回傳 (plan, 是否用到寬鬆解析)。"""
    plan = PL.parse(raw)
    if plan is not None:
        return plan, False
    i, j = raw.find("{"), raw.rfind("}")
    if i < 0 or j < i:
        return None, False
    try:
        d = json.loads(TRAIL_COMMA.sub(r"\1", raw[i:j + 1]))
    except json.JSONDecodeError:
        return None, False
    return (d.get("plan") if isinstance(d, dict) else None), True


def env_diag(raw, plan, sg):
    if G9.raw_obj(raw) is None or not isinstance(plan, list):
        return dict(parsed=False)
    on, hand = literal_sim(plan, sg)
    sim, ini = _rels(env(sg, on, hand)), _rels(initial(sg))
    la, lb = _rels(_grab(raw, "environment_after")), _rels(_grab(raw, "environment_before"))
    r = dict(parsed=True, after_ok=la is not None, before_ok=lb is not None, sim_hand=sorted(f"O{h}" for h in hand))
    if la is not None:
        r.update(llm_hand=sorted(la[0]), hand_match=la[0] == sim[0], ontop_match=la[1] == sim[1], under_match=la[2] == sim[2],
                 n_hand_llm=len(la[0]))
    if lb is not None:
        r.update(before_match=lb == ini)
    return r


def build_examples():
    ex11, ex_src, _ = G11.build_examples()
    sg, _ = PC.load_sg(PL.SG_ROOT / PG.EX_UNDER / "scene_graph.json")
    old_sg, new_sg = f"3D Scene Graph: {PG.sg_json(sg)}\n", f"3D Scene Graph: {G7.sg_json(sg)}\n"
    ex = []
    for e in ex11:
        if e.count(old_sg) != 1:
            raise ValueError("g11 範例場景圖不是恰好 1 次")
        out = []
        for ln in e.replace(old_sg, new_sg).split("\n"):
            if ln.startswith("Planner: "):
                d = json.loads(ln[9:])
                keep = {k: v for k, v in d.items() if k not in ("environment_before", "environment_after")}
                if json.dumps(dict(keep, environment_before=d["environment_before"], environment_after=d["environment_after"])) != ln[9:]:
                    raise ValueError("範例 Planner 行無法逐字重建")
                on, hand = literal_sim(d["plan"], sg)
                ln = "Planner: " + json.dumps(dict(keep, environment_before=initial(sg), environment_after=env(sg, on, hand)))
            out.append(ln)
        ex.append("\n".join(out))
    return ex, ex_src, ex11


def prompt_body(ex, task, sg, fbs):
    return (HEADER + "\n\n" + "\n\n".join(f"Example {k + 1}:\n{e}" for k, e in enumerate(ex))
            + f"\n\nNow solve the new task.\nInstruction: {task}\n3D Scene Graph: {G7.sg_json(sg)}\nThe trace is: {G8.trace_text(fbs)}").rstrip("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--out-root", default="llm_label_plan_stkb3_g12")
    ap.add_argument("--model", default=PL.MODEL, help="預設 LLaVA-NeXT 8B（plan_llava.chat，行為同原 g12）；其他純文字模型用 AutoModelForCausalLM＋其 chat template（使用者 2026-10-29：兩種模型先跑少量題比較）")
    ap.add_argument("--lenient-json", action="store_true", help="JSON 解析失敗時去掉 } 或 ] 前多出的逗號再解析（parse_lenient）")
    ap.add_argument("--repetition-penalty", type=float, help="明確指定（覆蓋模型 generation_config 預設，例 Qwen 1.05）")
    a = ap.parse_args()
    llava = a.model == PL.MODEL
    out_root = REPO / "data" / "eval" / a.out_root
    for sc in a.scenes:
        if sc == PG.EX_UNDER:
            raise ValueError(f"{sc} 是範例場景，不可當測試題")
        if not (PL.SG_ROOT / sc / "scene_graph.json").is_file():
            raise FileNotFoundError(PL.SG_ROOT / sc / "scene_graph.json")
        if not a.show_prompt and (out_root / sc).exists():
            raise FileExistsError(f"{out_root / sc} 已存在，不覆蓋")
    if llava:
        tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
        wrap = lambda txt: PL.chat([("user", txt)])
    else:
        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
        wrap = lambda txt: tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True)
    gen_kw = dict(max_new_tokens=MAX_NEW, do_sample=False)
    if a.repetition_penalty is not None:
        gen_kw.update(repetition_penalty=a.repetition_penalty)
    ex, ex_src, ex11 = build_examples()
    print(f"範例讀自 {ex_src.relative_to(REPO)}（g11 範例加回 under、重算 environment）", flush=True)
    if a.show_prompt:
        for sc in a.scenes:
            sg, _ = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            for n in sg["nodes"]:
                task = TASK_TMPL.format(i=n["id"], noun=PL.gt_noun(n["name"]))
                print(f"===== {sc} O{n['id']} 第一輪 prompt（chat 包裝後）=====\n{wrap(prompt_body(ex, task, sg, []))}"
                      f"\n===== end =====", flush=True)
        return
    proc = PC.OracleProc(ORACLE)
    try:
        t0 = time.perf_counter()
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        if llava:
            model = LlavaNextForConditionalGeneration.from_pretrained(
                PL.MODEL, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
        t_model_load = time.perf_counter() - t0
        for sc in a.scenes:
            sg, s0 = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            recs = []
            for n in sg["nodes"]:
                t = n["id"]; T0 = time.perf_counter()
                task = TASK_TMPL.format(i=t, noun=PL.gt_noun(n["name"]))
                fbs, rounds = [], []
                orc = PC.Oracle(proc, sc, len(sg["nodes"]))
                for r in range(PL.MAX_ROUNDS):
                    inp = tok(wrap(prompt_body(ex, task, sg, fbs)), return_tensors="pt", add_special_tokens=llava).to("cuda:0")
                    Lt = int(inp["input_ids"].shape[1])
                    if Lt + MAX_NEW > PL.CTX_LIMIT:
                        raise ValueError(f"{sc} O{t} round {r + 1}: prompt {Lt} + {MAX_NEW} > {PL.CTX_LIMIT}")
                    Tg = time.perf_counter()
                    with torch.inference_mode():
                        g = model.generate(**inp, **gen_kw)
                    t_gen = time.perf_counter() - Tg
                    n_out = int(g.shape[1] - Lt)
                    raw = tok.decode(g[0, Lt:], skip_special_tokens=True).strip()
                    plan, lenient_used = parse_lenient(raw) if a.lenient_json else (PL.parse(raw), False)
                    Tc = time.perf_counter()
                    ck = PC.check(plan, sg, s0, t, orc)
                    t_check = time.perf_counter() - Tc
                    dg = env_diag(raw, plan, sg)
                    rounds.append(dict(lenient_json_used=lenient_used, prompt_tokens=Lt, out_tokens=n_out, hit_max_new=n_out >= MAX_NEW, trace_in=list(fbs[-G8.TRACE_SIZE:]),
                                       raw=raw, plan=plan, check=ck, env_diag=dg, t_gen=t_gen, t_check=t_check))
                    print(f"{sc} O{t} r{r + 1} tok={Lt} out={n_out} feasible={ck['feasible']} kind={ck['fail_kind']} "
                          f"plan={json.dumps(plan)} fb={ck['feedback']}", flush=True)
                    if ck["feasible"]:
                        break
                    fbs.append(ck["feedback"])
                last = rounds[-1]["check"]
                result = "規劃成功" if last["feasible"] else "規劃失敗（6 輪皆不可行）"
                recs.append(dict(target=t, gt_name=n["name"], task=task, result=result, final_plan=rounds[-1]["plan"],
                                 final_feedback=last["feedback"], first_feasible=rounds[0]["check"]["feasible"],
                                 feasible=last["feasible"], infeasible_declared=False,
                                 n_rounds=len(rounds), rounds=rounds, oracle_llm=orc.log, n_checks_llm=orc.n_checks(),
                                 t_total=time.perf_counter() - T0))
                print(f"{sc} O{t}：{result}；生成 {len(rounds)} 次；t_total {recs[-1]['t_total']:.1f} s", flush=True)
            (out_root / sc).mkdir(parents=True)
            (out_root / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_llava_g12.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                lenient_json=a.lenient_json, model=a.model, chat=("plan_llava.chat（Llama-3）" if llava else "tokenizer.apply_chat_template（模型內建）"),
                quant="bnb 4bit nf4, compute fp16", decode=json.dumps(gen_kw),
                generation_config_effective={k: getattr(model.generation_config, k, None) for k in ("repetition_penalty", "do_sample", "temperature", "top_p", "top_k")},
                text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT,
                prompt_basis="g11（plan_llava_g11, commit 1bd2e8b）；變因 2 項：空位改工作空間球內離其他物體最遠、恢復 under（使用者 2026-10-28），無法逐項歸因",
                replan_input=f"每輪單一 user 訊息 + LLM³ trace（最多 {G8.TRACE_SIZE} 筆回饋）",
                header=HEADER, task_template=TASK_TMPL, examples=ex, examples_g11=ex11, examples_source=str(ex_src.relative_to(REPO)),
                scene_graph_text=G7.sg_json(sg), checker="llm_label/plan_check_g11.py（oracle 傳 g12）",
                oracle="llm_label/exec/grasp_oracle_g12.py（grasp_llm3 不改；moved/on 套用；spot：2 cm 網格、放下後重心在工作空間球（(0.35,0,0)、r 0.35 m）內者中取與其他物體凸包最小距離最大者，需 ≥ 2 cm）",
                env_diag="只記錄不回饋；literal_sim 照字面推演（自動放下；見 docstring）",
                t_model_load=t_model_load, timing="time.perf_counter 秒；t_check 含 oracle/MoveIt",
                scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)), scene_graph_meta=sg.get("build_meta"),
                limits="place 的手臂運動不檢查；每次 pick 的 RRT 從 HOME 起；不在 Webots 執行",
                transformers=__import__("transformers").__version__)), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
