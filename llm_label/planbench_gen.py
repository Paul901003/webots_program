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
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava as PL                       # noqa: E402  (MODEL / chat)

SYSTEM = "You are the planner assistant who comes up with correct plans."
ENGINE = "llava8b4bit"
MAX_NEW = 400
STOP = "[PLAN END]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--limit", type=int, help="只跑前 N 題（前期檢查用）")
    ap.add_argument("--engine", default=ENGINE, help="輸出資料夾名（responses/blocksworld/<engine>/）")
    a = ap.parse_args()
    pb = Path(a.repo) / "plan-bench"
    src = pb / "prompts" / "blocksworld" / "task_1_plan_generation.json"
    d = json.loads(src.read_text())
    ins = d["instances"][: a.limit] if a.limit else d["instances"]
    out_dir = pb / "responses" / "blocksworld" / a.engine
    out = out_dir / "task_1_plan_generation.json"
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")
    t0 = time.perf_counter()
    hp = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        PL.MODEL, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
    tok = hp.tokenizer
    t_load = time.perf_counter() - t0
    res, n_trunc = [], 0
    for k, it in enumerate(ins):
        inp = tok(PL.chat([("system", SYSTEM), ("user", it["query"])]), return_tensors="pt").to("cuda:0")
        Lt = int(inp["input_ids"].shape[1])
        Tg = time.perf_counter()
        with torch.inference_mode():
            g = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False, stop_strings=[STOP], tokenizer=tok)
        n_out = int(g.shape[1] - Lt)
        raw = tok.decode(g[0, Lt:], skip_special_tokens=True)
        n_trunc += n_out >= MAX_NEW
        res.append(dict(it, llm_raw_response=raw, prompt_tokens=Lt, out_tokens=n_out, t_gen=time.perf_counter() - Tg))
        print(f"[{k + 1}/{len(ins)}] id={it['instance_id']} tok={Lt} out={n_out} {raw[:80]!r}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(d, instances=res), indent=4))
    (out_dir / "build_meta.json").write_text(json.dumps(dict(
        script="llm_label/planbench_gen.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        engine=a.engine, source_prompts=str(src), planbench_commit="fc638a1", n_instances=len(res), limit=a.limit,
        model=PL.MODEL, quant="bnb 4bit nf4, compute fp16", text_only=True, system=SYSTEM,
        decode=f"greedy (do_sample=False), max_new_tokens={MAX_NEW}, stop_strings=[{STOP!r}]", chat="plan_llava.chat（Llama-3 header 格式）",
        n_hit_max_new=n_trunc, t_model_load=t_load, transformers=__import__("transformers").__version__), indent=1, ensure_ascii=False))
    print(f"寫入 {out}；{len(res)} 題；達 max_new {n_trunc}", flush=True)


if __name__ == "__main__":
    main()
