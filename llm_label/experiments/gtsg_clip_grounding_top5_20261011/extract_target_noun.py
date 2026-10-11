#!/home/cho/.pyenv/versions/llava/bin/python3
"""extract_target_noun.py — 由 LLaVA-NeXT 8B（純文字，不給圖）從指令抽出目標物名詞

用途（2026-10-11，arm-ros2-capture 題目：指令目標名詞 ↔ 節點語意特徵比對的指令端）：
  每場景每節點產一句測試指令 `Pick up the {GT 名詞}.`（本實驗自訂模板，非文獻），
  GT 名詞 = gt.json objects_full 去編號：去掉第一個 `_` 前的部分，`_` → 空格（009_gelatin_box → gelatin box）。
  LLaVA 只吃文字，要求輸出 JSON {"target": "<noun phrase>"}，greedy。

輸入：data/eval/llm_label_gtsg_clipb32_top5/<scene>/node_feats.npz（gt_names、node_ids，確保與節點同序）
輸出：同目錄 targets.json（已存在則 raise）——每句：node、gt_noun、instruction、raw、target、parse_ok；build_meta。
  JSON 解析失敗不 raise（屬模型輸出），記 parse_ok=false。

用法：llm_label/extract_target_noun.py nb3_scene0001 occb3_scene0001 stkb3_scene0001
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "data" / "eval" / "llm_label_gtsg_clipb32_top5"
MODEL = "llava-hf/llama3-llava-next-8b-hf"
MAX_NEW = 60
TEMPLATE = "Pick up the {noun}."
INSTR = ("You control a robot arm. Extract the target object that the robot must act on from the instruction below. "
         "Answer only with JSON: {{\"target\": \"<noun phrase>\"}}\n\nInstruction: {instruction}")


def gt_noun(full):
    return full.split("_", 1)[-1].replace("_", " ")


def prompt(instruction):
    return ("<|start_header_id|>user<|end_header_id|>\n\n" + INSTR.format(instruction=instruction)
            + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


def parse(txt):
    i = txt.find("{")
    if i < 0:
        return None
    try:
        j, _ = json.JSONDecoder().raw_decode(txt[i:])
    except json.JSONDecodeError:
        return None
    return j.get("target") if isinstance(j, dict) and isinstance(j.get("target"), str) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    for sc in a.scenes:
        if not (ROOT / sc / "node_feats.npz").is_file():
            raise FileNotFoundError(ROOT / sc / "node_feats.npz")
        if (ROOT / sc / "targets.json").exists():
            raise FileExistsError(f"{ROOT / sc / 'targets.json'} 已存在，不覆蓋")
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        MODEL, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
    tok = proc.tokenizer
    n_bad = 0
    for sc in a.scenes:
        z = np.load(ROOT / sc / "node_feats.npz")
        recs = []
        for nid, full in zip(z["node_ids"].tolist(), z["gt_names"].tolist()):
            noun = gt_noun(full)
            ins = TEMPLATE.format(noun=noun)
            inp = tok(prompt(ins), return_tensors="pt").to("cuda:0")      # 純文字：不經 image processor
            with torch.inference_mode():
                g = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
            txt = tok.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            t = parse(txt)
            n_bad += t is None
            recs.append(dict(node=nid, gt_name=full, gt_noun=noun, instruction=ins, raw=txt,
                             target=t, parse_ok=t is not None))
            print(f"{sc} node{nid} {ins!r} -> {txt!r}", flush=True)
        res = dict(scene=sc, targets=recs, build_meta=dict(
            script="llm_label/extract_target_noun.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
            model=MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"greedy, max_new_tokens={MAX_NEW}",
            text_only=True, instruction_template=TEMPLATE + " (本實驗自訂測試模板)",
            gt_noun_rule="objects_full 去掉第一個 '_' 前的部分，'_' → 空格", prompt=prompt("{instruction}"),
            transformers=__import__("transformers").__version__))
        (ROOT / sc / "targets.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"parse failures: {n_bad}")


if __name__ == "__main__":
    main()
