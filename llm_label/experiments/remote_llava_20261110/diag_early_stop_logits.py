#!/home/cho/.pyenv/versions/llava/bin/python3
"""diag_early_stop_logits.py — 中途停止輪：在模型結束的那一步，看下一個 token 的前 5 名機率；並印出輸入場景圖中同一物體的原文對照
（使用者 2026-11-11「為什麼會這樣」）。prompt 重建與選輪同 diag_early_stop_local.py（import 其選輪結果，不載模型兩次）。
輸入：prompt＋遠端輸出 token（去掉最後的 eot），一次 forward 取最後位置的 logits（greedy 下即當時的選擇分佈）。
"""
import json, sys, re
from pathlib import Path
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label")); import plan_llava as PL; import plan_llava_g8 as G8
ROOT = REPO / "data/eval/llm_label_plan_t2_stkb_strat_k10_8b"
picks = []
for f in sorted(ROOT.glob("*/plans.json")):
    D = json.loads(f.read_text()); bm = D["build_meta"]
    for t in D["tasks"]:
        for k, r in enumerate(t["rounds"]):
            raw = r["raw"]; i = raw.find("{")
            try: json.JSONDecoder().raw_decode(raw[i:]); continue
            except json.JSONDecodeError as e:
                if not (e.msg.startswith("Unterminated") and r["out_tokens"] < 800): continue
            body = (bm["header"] + "\n\n" + "\n\n".join(f"Example {j + 1}:\n{e}" for j, e in enumerate(bm["examples"]))
                    + f"\n\nNow solve the new task.\nInstruction: {t['instruction']}\n3D Scene Graph: {bm['scene_graph_text']}"
                    + f"\nThe trace is: {G8.trace_text(r['trace_in'])}").rstrip("\n")
            picks.append((D["scene"], t["a"], t["b"], k + 1, PL.chat([("user", body)]), r, bm["scene_graph_text"]))
picks = picks[:int(sys.argv[1]) if len(sys.argv) > 1 else 2]
tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
model = LlavaNextForConditionalGeneration.from_pretrained(PL.MODEL, local_files_only=True, quantization_config=qc, device_map="cuda:0").eval()
for sc, a, b, rd, text, r, sgt in picks:
    p = tok(text, return_tensors="pt", add_special_tokens=True)["input_ids"]
    with torch.inference_mode():
        g = model.generate(p.to("cuda:0"), max_new_tokens=800, do_sample=False, repetition_penalty=1.0)
        ids = g[:, :-1]  # 去掉最後的 eot
        if g[0, -1].item() != 128009: raise RuntimeError("最後不是 eot")
        pr = torch.softmax(model(input_ids=ids).logits[0, -1].float(), -1)
    top = torch.topk(pr, 5)
    oid = re.findall(r'"id": "(O\d)"', r["raw"])[-1]
    m = re.search(r'\{"id": "%s"[^}]*\}' % oid, sgt)
    print(f"== {sc} O{a}→O{b} r{rd} 輸出 {g.shape[1]-p.shape[1]} token；停在物體 {oid}")
    print("  前5名:", [(repr(tok.decode([i])), round(v.item(), 3)) for v, i in zip(top.values, top.indices)])
    print("  輸入場景圖該物體:", m.group(0) if m else None)
    print("  模型抄寫到:", r["raw"][r["raw"].rfind('{"id": "%s"' % oid):])
