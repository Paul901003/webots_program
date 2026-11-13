#!/home/cho/.pyenv/versions/llava/bin/python3
"""diag_early_stop_cause.py — 找「抄場景圖中途輸出 <|eot_id|>」的原因（使用者 2026-11-11「我要知道原因」）。只診斷，不改正式結果。
資料：data/eval/llm_label_plan_t2_stkb_strat_k10_8b/*/plans.json（遠端 g17s 正式輸出）中 N5/N6 的全部輪
  （分「中途停止」＝JSON Unterminated 且 out_tokens<800；「完整」＝raw_decode 成功）。
做法（teacher forcing，一次 forward，不生成）：輸入＝prompt（同 diag_early_stop_local 重建，斷言 token 數＝prompt_tokens）＋遠端輸出文字 token
  （raw 以 add_special_tokens=False 重新 tokenize）。每個輸出位置取下一 token 機率分佈。
  自我檢查：每位置 argmax＝實際下一 token 的比例（greedy 應≈1；不符則重 tokenize 有偏差）。
  量 1（基準）：environment_before 段內，每個位置 P(eot)；記最大值與其前一個 token。
  量 2（改範例）：3 個範例的 environment_before 改成該範例自己的 3D Scene Graph 原文（含前後左右；原本只有上下），其餘不動；
     同一輸出前綴下重算 P(eot)。只是探針，不是新 protocol。
輸出：同資料夾 diag_early_stop_cause.json；stdout 摘要。
"""
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava as PL      # noqa: E402
import plan_llava_g8 as G8   # noqa: E402

ROOT = REPO / "data/eval/llm_label_plan_t2_stkb_strat_k10_8b"
EOT = 128009
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9


def ex_full_env(e):
    sg = re.search(r"3D Scene Graph: (\{.*?\})\n", e).group(1)
    i = e.index('"environment_before": ') + len('"environment_before": ')
    obj, n = json.JSONDecoder().raw_decode(e[i:])
    return e[:i] + sg + e[i + n:]


def body(bm, exs, t, r):
    return (bm["header"] + "\n\n" + "\n\n".join(f"Example {j + 1}:\n{e}" for j, e in enumerate(exs))
            + f"\n\nNow solve the new task.\nInstruction: {t['instruction']}\n3D Scene Graph: {bm['scene_graph_text']}"
            + f"\nThe trace is: {G8.trace_text(r['trace_in'])}").rstrip("\n")


rows = []
for f in sorted(ROOT.glob("*/plans.json")):
    D = json.loads(f.read_text()); bm = D["build_meta"]
    for t in D["tasks"]:
        if t["n_obj"] < 5:
            continue
        for k, r in enumerate(t["rounds"]):
            raw = r["raw"]; i = raw.find("{")
            try:
                json.JSONDecoder().raw_decode(raw[i:]); grp = "完整"
            except json.JSONDecodeError as e:
                if not (e.msg.startswith("Unterminated") and r["out_tokens"] < 800):
                    continue
                grp = "中途停止"
            rows.append(dict(scene=D["scene"], n=t["n_obj"], a=t["a"], b=t["b"], round=k + 1, grp=grp, bm=bm, t=t, r=r))
rows = rows[:LIMIT]
ex_mod = None
tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
model = LlavaNextForConditionalGeneration.from_pretrained(PL.MODEL, local_files_only=True, quantization_config=qc, device_map="cuda:0").eval()


def probe(text, raw, Lt_expect=None):
    p = tok(text, add_special_tokens=True)["input_ids"]
    if Lt_expect is not None and len(p) != Lt_expect:
        raise RuntimeError(f"prompt {len(p)} != {Lt_expect}")
    o = tok(raw, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p + o], device="cuda:0")
    with torch.inference_mode():
        lp = torch.softmax(model(input_ids=ids).logits[0, len(p) - 1:].float(), -1)  # 位置 j 預測輸出第 j 個 token；最後一列＝輸出結束後
    agree = (lp[:-1].argmax(-1).cpu() == torch.tensor(o)).float().mean().item()
    pe = lp[:, EOT].cpu()
    # environment_before 段的輸出 token 範圍
    cum = [len(tok.decode(o[:j])) for j in range(len(o) + 1)]
    eb = raw.find('"environment_before"'); ea = raw.find('"environment_after"'); ea = ea if ea > 0 else len(raw)
    js = [j for j in range(len(o) + 1) if eb <= cum[j] <= ea]   # 位置 j：已輸出 j 個 token 後預測下一個
    jm = max(js, key=lambda j: pe[j].item())
    return dict(agree=agree, p_eot_end=pe[len(o)].item(), p_eot_max_envb=pe[jm].item(), max_at_prev=tok.decode(o[max(0, jm - 3):jm]),
                n_out=len(o))


out = []
for k, w in enumerate(rows):
    bm, t, r = w["bm"], w["t"], w["r"]
    if ex_mod is None:
        ex_mod = [ex_full_env(e) for e in bm["examples"]]
    if bm["examples"] != rows[0]["bm"]["examples"]:
        raise RuntimeError("範例不一致")
    base = probe(PL.chat([("user", body(bm, bm["examples"], t, r))]), r["raw"], r["prompt_tokens"])
    mod = probe(PL.chat([("user", body(bm, ex_mod, t, r))]), r["raw"])
    rec = dict({x: w[x] for x in ("scene", "n", "a", "b", "round", "grp")}, base=base, mod=mod)
    out.append(rec)
    print(f"[{k + 1}/{len(rows)}] {w['scene']} O{w['a']}→O{w['b']} r{w['round']} {w['grp']} 一致{base['agree']:.3f} "
          f"結尾P(eot) 基準{base['p_eot_end']:.3f} 改範例{mod['p_eot_end']:.3f}｜env_before 內最大P(eot) 基準{base['p_eot_max_envb']:.3f}"
          f"（前文{base['max_at_prev']!r}） 改範例{mod['p_eot_max_envb']:.3f}", flush=True)
(Path(__file__).with_suffix(".json")).write_text(json.dumps(dict(example_mod=ex_mod, rounds=out), ensure_ascii=False, indent=1))
