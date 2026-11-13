#!/home/cho/.pyenv/versions/llava/bin/python3
"""diag_eot_by_word.py — environment_before 段內，依「剛寫完的關係詞」分組統計下一 token 為 <|eot_id|> 的機率（使用者 2026-11-11「我要知道原因」）。
接續 diag_early_stop_cause.py 的發現：完整輪在 env_before 內 P(eot) 最大處也都在 "left / "right 之後。本檔檢查是否只有左右詞會引出 eot。
資料／prompt 重建／teacher forcing 同 diag_early_stop_cause.py（N5/N6 全部「完整」與「中途停止」輪；argmax 一致率自我檢查）。
分組：位置 j 的前一個輸出 token（去前後空白與引號）若是關係詞的第一個 token（left / right / behind / in / under / ontop / inside），
  記 P(eot)。中途停止輪的最後位置（＝實際輸出 eot 處）另記，不混入。
輸出：同資料夾 diag_eot_by_word.json；stdout 每組 位置數 / 平均 / 中位 / P>0.1 比例 / 最大。
"""
import json
import statistics as S
import sys
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava as PL      # noqa: E402
import plan_llava_g8 as G8   # noqa: E402

ROOT = REPO / "data/eval/llm_label_plan_t2_stkb_strat_k10_8b"
EOT = 128009
WORDS = ("left", "right", "behind", "in", "under", "ontop", "inside")

rows = []
for f in sorted(ROOT.glob("*/plans.json")):
    D = json.loads(f.read_text()); bm = D["build_meta"]
    for t in D["tasks"]:
        if t["n_obj"] < 5:
            continue
        for r in t["rounds"]:
            raw = r["raw"]; i = raw.find("{")
            try:
                json.JSONDecoder().raw_decode(raw[i:]); grp = "完整"
            except json.JSONDecodeError as e:
                if not (e.msg.startswith("Unterminated") and r["out_tokens"] < 800):
                    continue
                grp = "中途停止"
            body = (bm["header"] + "\n\n" + "\n\n".join(f"Example {j + 1}:\n{e}" for j, e in enumerate(bm["examples"]))
                    + f"\n\nNow solve the new task.\nInstruction: {t['instruction']}\n3D Scene Graph: {bm['scene_graph_text']}"
                    + f"\nThe trace is: {G8.trace_text(r['trace_in'])}").rstrip("\n")
            rows.append((grp, PL.chat([("user", body)]), r))
tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
model = LlavaNextForConditionalGeneration.from_pretrained(PL.MODEL, local_files_only=True, quantization_config=qc, device_map="cuda:0").eval()
P = defaultdict(list); stop_last = []; agrees = []
for k, (grp, text, r) in enumerate(rows):
    p = tok(text, add_special_tokens=True)["input_ids"]
    if len(p) != r["prompt_tokens"]:
        raise RuntimeError(f"prompt {len(p)} != {r['prompt_tokens']}")
    raw = r["raw"]; o = tok(raw, add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        lp = torch.softmax(model(input_ids=torch.tensor([p + o], device="cuda:0")).logits[0, len(p) - 1:].float(), -1)
    agrees.append((lp[:-1].argmax(-1).cpu() == torch.tensor(o)).float().mean().item())
    pe = lp[:, EOT].cpu().tolist()
    cum = [len(tok.decode(o[:j])) for j in range(len(o) + 1)]
    eb = raw.find('"environment_before"'); ea = raw.find('"environment_after"'); ea = ea if ea > 0 else len(raw)
    for j in range(1, len(o) + (0 if grp == "中途停止" else 1)):
        if eb <= cum[j] <= ea:
            w = tok.decode([o[j - 1]]).strip().strip('"').strip()
            P[(grp, w if w in WORDS else "其他")].append(pe[j])
    if grp == "中途停止":
        stop_last.append(dict(prev=tok.decode(o[-3:]), p_eot=pe[len(o)]))
    if (k + 1) % 50 == 0:
        print(f"{k + 1}/{len(rows)}", flush=True)
print(f"輪數 {len(rows)}；argmax 一致率 最小 {min(agrees):.3f} 中位 {S.median(agrees):.3f}")
print("組\t前一個詞\t位置數\t平均P(eot)\t中位\tP>0.1比例\t最大")
for (g, w), v in sorted(P.items()):
    print(f"{g}\t{w}\t{len(v)}\t{S.mean(v):.4f}\t{S.median(v):.4f}\t{sum(x > 0.1 for x in v) / len(v):.3f}\t{max(v):.3f}")
print(f"中途停止輪實際停止處 P(eot)：中位 {S.median([s['p_eot'] for s in stop_last]):.3f}，最小 {min(s['p_eot'] for s in stop_last):.3f}")
(Path(__file__).with_suffix(".json")).write_text(json.dumps(dict(
    stats={f"{g}|{w}": dict(n=len(v), mean=S.mean(v), median=S.median(v), frac_gt_0p1=sum(x > 0.1 for x in v) / len(v), max=max(v))
           for (g, w), v in P.items()}, stop_last=stop_last, agree=agrees), ensure_ascii=False, indent=1))
