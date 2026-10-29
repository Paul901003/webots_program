#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_g15.py — g15：同 plan_llava_g12，唯一變因：送進模型的 prompt 中 ontop_of 一律改寫為 on_top_of（使用者 2026-10-30「換成on_top_of跑失敗場」）。
  動機：ontop_of 為 SayPlan 用語，非一般英文；正式結果與 g14 的 chain_of_thought 多次把 ontop_of/under 方向用反（RESULT.md），
    驗證「用詞 ontop_of 讓模型混淆」是否成立（待驗證假設）。pick 規則用 g12 原句（不含 g14 的 under 句）。
  改法：整份 prompt 文字（HEADER、範例 CoT/場景圖/environment、測試場景圖、trace 回饋）在送模型前做 str.replace("ontop_of", "on_top_of")；
    g12 prompt 原本 on_top_of 出現 0 次、ontop_of 全為此用語（已盤點）。檢查器與 oracle 不改，plans.json 內 check.feedback 仍記檢查器原字串（ontop_of），
    實際送入模型的 trace 在 rounds[].trace_in 記錄改寫後字串。env_diag（只記錄）解析 LLM 輸出前把 on_top_of 還原為 ontop_of。
  不變：其餘全部同 g12（範例、under、回饋內容、trace、6 輪、greedy、oracle grasp_oracle_g12、檢查器 plan_check_g11、--lenient-json 等）。
輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3_g15/<scene>/plans.json（--out-root 可改）
用法：ROS_DOMAIN_ID=58 llm_label/plan_llava_g15.py stkb3_scene0013 [--out-root llm_label_plan_stkb3_g15_8b] [--model ...] [--repetition-penalty 1.0] [--lenient-json] [--show-prompt]
"""
import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g11 as PC                   # noqa: E402
import plan_llava as PL                       # noqa: E402
import plan_llava_g7 as G7                    # noqa: E402  (sg_json：含 under)
import plan_llava_g8 as G8                    # noqa: E402  (TRACE_SIZE)
import plan_llava_g12 as G12                  # noqa: E402  (HEADER / prompt_body / parse_lenient / env_diag / build_examples)

OLD_TERM, NEW_TERM = "ontop_of", "on_top_of"
if NEW_TERM in G12.HEADER:
    raise RuntimeError("g12 HEADER 已含 on_top_of，改寫會混淆")
HEADER = G12.HEADER


def prompt_body(ex, task, sg, fbs):
    return G12.prompt_body(ex, task, sg, fbs).replace(OLD_TERM, NEW_TERM)


def env_diag(raw, plan, sg):
    return G12.env_diag(raw.replace(NEW_TERM, OLD_TERM), plan, sg)


MAX_NEW, TASK_TMPL, ORACLE = G12.MAX_NEW, G12.TASK_TMPL, G12.ORACLE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--out-root", default="llm_label_plan_stkb3_g15")
    ap.add_argument("--model", default=PL.MODEL, help="預設 LLaVA-NeXT 8B（plan_llava.chat）；其他純文字模型用 AutoModelForCausalLM＋其 chat template")
    ap.add_argument("--lenient-json", action="store_true", help="同 g12：JSON 解析失敗時去掉 } 或 ] 前多出的逗號再解析")
    ap.add_argument("--repetition-penalty", type=float, help="明確指定（覆蓋模型 generation_config 預設）")
    a = ap.parse_args()
    llava = a.model == PL.MODEL
    out_root = REPO / "data" / "eval" / a.out_root
    for sc in a.scenes:
        if sc == G12.PG.EX_UNDER:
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
    ex, ex_src, ex11 = G12.build_examples()
    if a.show_prompt:
        for sc in a.scenes:
            sg, _ = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            for n in sg["nodes"]:
                task = TASK_TMPL.format(i=n["id"], noun=PL.gt_noun(n["name"]))
                print(f"===== {sc} O{n['id']} 第一輪 prompt（chat 包裝後）=====\n{wrap(prompt_body(ex, task, sg, []))}"
                      f"\n===== end =====", flush=True)
        return
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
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
                    plan, lenient_used = G12.parse_lenient(raw) if a.lenient_json else (PL.parse(raw), False)
                    Tc = time.perf_counter()
                    ck = PC.check(plan, sg, s0, t, orc)
                    t_check = time.perf_counter() - Tc
                    dg = env_diag(raw, plan, sg)
                    rounds.append(dict(lenient_json_used=lenient_used, prompt_tokens=Lt, out_tokens=n_out, hit_max_new=n_out >= MAX_NEW, trace_in=[f.replace(OLD_TERM, NEW_TERM) for f in fbs[-G8.TRACE_SIZE:]],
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
                script="llm_label/plan_llava_g15.py", built=datetime.datetime.now().isoformat(timespec="seconds"), commit=commit,
                lenient_json=a.lenient_json, model=a.model, chat=("plan_llava.chat（Llama-3）" if llava else "tokenizer.apply_chat_template（模型內建）"),
                quant="bnb 4bit nf4, compute fp16", decode=json.dumps(gen_kw),
                generation_config_effective={k: getattr(model.generation_config, k, None) for k in ("repetition_penalty", "do_sample", "temperature", "top_p", "top_k")},
                text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT,
                prompt_basis="g12（plan_llava_g12, commit 2569f19）；唯一變因：送模型的 prompt 全文 ontop_of → on_top_of（使用者 2026-10-30）",
                term_change=dict(old=OLD_TERM, new=NEW_TERM, scope="整份 prompt 文字；檢查器回饋原字串不改、送模型前改寫"),
                replan_input=f"每輪單一 user 訊息 + LLM³ trace（最多 {G8.TRACE_SIZE} 筆回饋）",
                header_g12=HEADER, header_sent=HEADER.replace(OLD_TERM, NEW_TERM), task_template=TASK_TMPL, examples=ex, examples_g11=ex11, examples_source=str(ex_src.relative_to(REPO)),
                scene_graph_text=G7.sg_json(sg), checker="llm_label/plan_check_g11.py（oracle 傳 g12）",
                oracle="llm_label/exec/grasp_oracle_g12.py（同 g12）",
                env_diag="只記錄不回饋；同 g12（解析前 on_top_of 還原為 ontop_of）",
                t_model_load=t_model_load, timing="time.perf_counter 秒；t_check 含 oracle/MoveIt",
                scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)), scene_graph_meta=sg.get("build_meta"),
                limits="place 的手臂運動不檢查；每次 pick 的 RRT 從 HOME 起；不在 Webots 執行",
                transformers=__import__("transformers").__version__)), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
