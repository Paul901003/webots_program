#!/home/cho/.pyenv/versions/llava/bin/python3
"""diag_early_stop_local.py — 遠端正式跑「字串中途停止」輪在本機重生成比對（使用者 2026-11-11「好」；只診斷，不取代遠端正式結果）。
資料：data/eval/llm_label_plan_t2_stkb_strat_k10_8b/*/plans.json（plan_llava_g17s.py 遠端輸出）。
選輪：依場景名排序後，前 N 個「JSON 錯誤為 Unterminated string 且 out_tokens < 800」的輪（固定、可重現）。
prompt 重建：PL.chat([("user", HEADER + 範例 + 題目 + build_meta.scene_graph_text + G8.trace_text(trace_in))])，
  與 plan_llava_g17.prompt_body 同式；斷言本機 token 數＝該輪 prompt_tokens。
本機生成：同遠端設定（bnb 4bit nf4 compute fp16、greedy、repetition_penalty 1.0、max_new 800），另記最後 5 個 token id 與含特殊 token 的解碼。
輸出：印出比對；寫 llm_label/experiments/remote_llava_20261110/diag_early_stop_local.json。
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava as PL      # noqa: E402
import plan_llava_g8 as G8   # noqa: E402

ROOT = REPO / "data/eval/llm_label_plan_t2_stkb_strat_k10_8b"
N_PICK = int(sys.argv[1]) if len(sys.argv) > 1 else 2
MAX_NEW = 800

picks = []
for f in sorted(ROOT.glob("*/plans.json")):
    D = json.loads(f.read_text()); bm = D["build_meta"]
    for t in D["tasks"]:
        for k, r in enumerate(t["rounds"]):
            raw = r["raw"]; i = raw.find("{")
            try:
                json.JSONDecoder().raw_decode(raw[i:]); continue
            except json.JSONDecodeError as e:
                if not (e.msg.startswith("Unterminated") and r["out_tokens"] < MAX_NEW):
                    continue
            body = (bm["header"] + "\n\n" + "\n\n".join(f"Example {j + 1}:\n{e}" for j, e in enumerate(bm["examples"]))
                    + f"\n\nNow solve the new task.\nInstruction: {t['instruction']}\n3D Scene Graph: {bm['scene_graph_text']}"
                    + f"\nThe trace is: {G8.trace_text(r['trace_in'])}").rstrip("\n")
            picks.append(dict(scene=D["scene"], a=t["a"], b=t["b"], round=k + 1, text=PL.chat([("user", body)]), remote=r))
            if len(picks) >= N_PICK:
                break
        if len(picks) >= N_PICK:
            break
    if len(picks) >= N_PICK:
        break
if len(picks) != N_PICK:
    raise RuntimeError(f"只找到 {len(picks)} 輪")

tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
model = LlavaNextForConditionalGeneration.from_pretrained(PL.MODEL, local_files_only=True, quantization_config=qc, device_map="cuda:0").eval()
import transformers, bitsandbytes  # noqa: E401,E402
env = dict(torch=torch.__version__, transformers=transformers.__version__, bitsandbytes=bitsandbytes.__version__,
           gpu=torch.cuda.get_device_name(0), eos_token_id=model.generation_config.eos_token_id)
print("本機", env, flush=True)
out = []
for p in picks:
    inp = tok(p["text"], return_tensors="pt", add_special_tokens=True).to("cuda:0")
    Lt = int(inp["input_ids"].shape[1])
    if Lt != p["remote"]["prompt_tokens"]:
        raise RuntimeError(f"{p['scene']} 重建 prompt {Lt} != 遠端 {p['remote']['prompt_tokens']}")
    with torch.inference_mode():
        g = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0)
    ids = g[0, Lt:].tolist()
    raw = tok.decode(ids, skip_special_tokens=True).strip()
    rr = p["remote"]["raw"]
    k = next((i for i in range(min(len(raw), len(rr))) if raw[i] != rr[i]), min(len(raw), len(rr)))
    rec = dict(scene=p["scene"], a=p["a"], b=p["b"], round=p["round"], prompt_tokens=Lt,
               remote_out_tokens=p["remote"]["out_tokens"], local_out_tokens=len(ids), identical=raw == rr, first_diff_char=k,
               local_last5_ids=ids[-5:], local_last5_decoded=tok.decode(ids[-5:], skip_special_tokens=False),
               remote_tail=rr[-120:], local_tail=raw[-120:], local_parse_ok=PL.parse(raw) is not None)
    out.append(rec)
    print(json.dumps(rec, ensure_ascii=False, indent=1), flush=True)
(Path(__file__).with_suffix(".json")).write_text(json.dumps(dict(env=env, rounds=out), ensure_ascii=False, indent=1))
