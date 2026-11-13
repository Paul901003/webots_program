#!/home/cho/.pyenv/versions/llava/bin/python3
"""planbench_gen.py — PlanBench Blocksworld Task 1（plan generation, one-shot）原設定，只把模型換成我們的 LLaVA-NeXT 8B。

使用者 2026-10-28 確認（「先把 planbench 換成我們的模型」）：
  目的：同任務、同 prompt、同評分下，比較我們的模型與 GPT-4（repo 附 gpt-4_chat 結果 157/500）。
  資料：PlanBench 官方 repo karthikv792/LLMs-Planning（commit fc638a1）plan-bench/prompts/blocksworld/task_1_plan_generation.json，500 題，
    prompt 原文不改（只當資料讀，不執行 repo 程式）。
  呼叫方式照 repo utils/llm_utils.py 的 '_chat' 分支：system「You are the planner assistant who comes up with correct plans.」＋ user＝query，temperature 0。
  模型：llava-hf/llama3-llava-next-8b-hf，bnb 4-bit nf4（compute fp16），只輸入文字，greedy；chat 包裝用 plan_llava.chat（Llama-3 格式，同 g1–g13）。
  輸出長度：max_new_tokens 400，stop_strings ["[PLAN END]"]（repo 對 BLOOM 的處理：遇 [PLAN END] 截斷；GPT-4 回應亦以 [PLAN END] 結尾）。
  輸出：PlanBench response 格式（prompt 檔的 instances 各加 llm_raw_response），寫到 <repo>/plan-bench/responses/blocksworld/<engine>/task_1_plan_generation.json，
    engine＝llava8b4bit；另寫 build_meta 到同目錄 build_meta.json。檔案已存在則 raise（不覆蓋）。評分另以 repo 的 response_evaluation.py（VAL）。
用法：llm_label/planbench_gen.py --repo <LLMs-Planning 路徑> [--limit 50]
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import torch
from transformers import (AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig,
                          LlavaNextForConditionalGeneration)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava as PL                       # noqa: E402  (MODEL / chat)

SYSTEM = "You are the planner assistant who comes up with correct plans."
ENGINE = "llava8b4bit"
MAX_NEW = 400
STOP = "[PLAN END]"


def bloom_cut(response):
    """repo plan-bench/utils/llm_utils.py send_query bloom 分支（第 20–26 行）逐字照抄。"""
    resp_string = ""
    for line in response.split('\n'):
        if '[PLAN END]' in line:
            break
        else:
            resp_string += f'{line}\n'
    return resp_string


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--limit", type=int, help="只跑前 N 題（前期檢查用）")
    ap.add_argument("--engine", default=ENGINE, help="輸出資料夾名（responses/blocksworld/<engine>/）")
    ap.add_argument("--prompt-source", choices=("file", "gpt4"), default="file",
                    help="file＝prompts/…/task_1_plan_generation.json；gpt4＝results/blocksworld/gpt-4_chat/… 每題 query（GPT-4 當時收到的版本，原樣含 instance 12 殘留）")
    ap.add_argument("--no-stop", action="store_true", help="不設 stop_strings（照 repo send_query 的 _chat 分支）")
    ap.add_argument("--stop", default=STOP, help="停止詞（預設 [PLAN END]；[STATEMENT]＝repo 文字接龍分支、論文 text-davinci-002 的設定）；輸出結尾的停止詞會去掉（同 OpenAI API）")
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    ap.add_argument("--bloom-cut", action="store_true", help="照 repo utils/llm_utils.py send_query 的 bloom 分支：只保留第一個含 [PLAN END] 的行之前的內容（完整原文另存 llm_raw_response_full）")
    ap.add_argument("--repetition-penalty", type=float, help="明確指定（覆蓋模型 generation_config 預設，例 Qwen 1.05）")
    ap.add_argument("--model", default=PL.MODEL, help="預設 LLaVA-NeXT 8B（plan_llava.chat）；其他純文字模型用 AutoModelForCausalLM＋該 tokenizer 的 chat template")
    a = ap.parse_args()
    pb = Path(a.repo) / "plan-bench"
    src = pb / "prompts" / "blocksworld" / "task_1_plan_generation.json"
    d = json.loads(src.read_text())
    if a.prompt_source == "gpt4":
        gq = {i["instance_id"]: i["query"] for i in json.loads((pb / "results" / "blocksworld" / "gpt-4_chat" / "task_1_plan_generation.json").read_text())["instances"]}
        if sorted(gq) != sorted(i["instance_id"] for i in d["instances"]):
            raise ValueError("GPT-4 結果檔與 prompt 檔的 instance_id 不一致")
        d = dict(d, instances=[dict(i, query=gq[i["instance_id"]]) for i in d["instances"]])
    ins = d["instances"][: a.limit] if a.limit else d["instances"]
    gen_kw = dict(max_new_tokens=a.max_new, do_sample=False)
    if not a.no_stop:
        gen_kw.update(stop_strings=[a.stop])
    if a.repetition_penalty is not None:
        gen_kw.update(repetition_penalty=a.repetition_penalty)
    out_dir = pb / "responses" / "blocksworld" / a.engine
    out = out_dir / "task_1_plan_generation.json"
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")
    t0 = time.perf_counter()
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    llava = a.model == PL.MODEL
    if llava:
        tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
        model = LlavaNextForConditionalGeneration.from_pretrained(
            PL.MODEL, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
        wrap = lambda qtext: PL.chat([("system", SYSTEM), ("user", qtext)])
        chat_desc = "plan_llava.chat（Llama-3 header 格式）"
    else:
        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
        wrap = lambda qtext: tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": qtext}],
                                                     tokenize=False, add_generation_prompt=True)
        chat_desc = "tokenizer.apply_chat_template（模型內建 chat template）, add_generation_prompt=True"
    from huggingface_hub import scan_cache_dir
    revs = [r.commit_hash for repo in scan_cache_dir().repos if repo.repo_id == a.model for r in repo.revisions]
    print(f"model {a.model} rev {revs} GPU 記憶體 {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    t_load = time.perf_counter() - t0
    res, n_trunc = [], 0
    for k, it in enumerate(ins):
        inp = tok(wrap(it["query"]), return_tensors="pt", add_special_tokens=llava).to("cuda:0")
        Lt = int(inp["input_ids"].shape[1])
        Tg = time.perf_counter()
        with torch.inference_mode():
            g = model.generate(**inp, tokenizer=tok, **gen_kw)
        n_out = int(g.shape[1] - Lt)
        raw = tok.decode(g[0, Lt:], skip_special_tokens=True)
        if not a.no_stop and a.stop != STOP and raw.rstrip().endswith(a.stop):
            raw = raw.rstrip()[: -len(a.stop)]
        n_trunc += n_out >= a.max_new
        full = raw
        if a.bloom_cut:
            raw = bloom_cut(raw)
        res.append(dict(it, llm_raw_response=raw, llm_raw_response_full=full, prompt_tokens=Lt, out_tokens=n_out, t_gen=time.perf_counter() - Tg))
        print(f"[{k + 1}/{len(ins)}] id={it['instance_id']} tok={Lt} out={n_out} {raw[:80]!r}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(d, instances=res), indent=4))
    (out_dir / "build_meta.json").write_text(json.dumps(dict(
        script="llm_label/planbench_gen.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        engine=a.engine, source_prompts=str(src), planbench_commit="fc638a1", n_instances=len(res), limit=a.limit,
        model=a.model, model_revision=revs, gpu_mem_gib=torch.cuda.max_memory_allocated() / 2**30, quant="bnb 4bit nf4, compute fp16", text_only=True, system=SYSTEM,
        decode=json.dumps({k: v for k, v in gen_kw.items()}), prompt_source=a.prompt_source, bloom_cut=a.bloom_cut,
        generation_config_effective={k: getattr(model.generation_config, k, None) for k in ("repetition_penalty", "do_sample", "temperature", "top_p", "top_k")}, chat=chat_desc,
        n_hit_max_new=n_trunc, t_model_load=t_load, transformers=__import__("transformers").__version__), indent=1, ensure_ascii=False))
    print(f"寫入 {out}；{len(res)} 題；達 max_new {n_trunc}", flush=True)


if __name__ == "__main__":
    main()
