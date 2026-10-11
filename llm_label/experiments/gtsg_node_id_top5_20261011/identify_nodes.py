#!/home/cho/.pyenv/versions/llava/bin/python3
"""identify_nodes.py — GT 場景圖節點語意辨識：每節點前 K 張遮罩裁切一次餵 LLaVA-NeXT 8B（開放詞彙）

用途（2026-10-11，arm-ros2-capture 題目 Phase 2 第一步；第二步任務規劃另檔）：
  讀 prep_gt_node_views.py 產的 node_views.json + crops/，每個節點「一次推論、多張圖」，
  要求輸出 JSON {"name": 短名詞片語, "attributes": 顏色/形狀/材質}。不給候選名詞。

環境：pyenv `llava`（transformers 5.17；webots_visual_hull 的 4.30.2 載不了 LlavaNext，已實測）。
模型：llava-hf/llama3-llava-next-8b-hf（HF cache，local_files_only），4-bit（bitsandbytes nf4）。
Prompt：手寫 llama3 格式，`View k: <image>` 與文字交錯（預設 chat_template 會把圖全排在前面，
  無法交錯，已讀 chat_template.json 確認）。greedy decode，max_new_tokens=MAX_NEW。

輸入：data/eval/<--root>/<scene>/{node_views.json, crops/}（預設 llm_label_gtsg_llava_next8b_top5）
輸出：同目錄 node_labels.json（已存在則 raise）——每節點：用到的 crops、原始輸出、解析結果、
  prompt token 數、耗時；build_meta 記 prompt 全文、模型、量化、GPU 顯存峰值。
  JSON 解析失敗不 raise（屬模型輸出結果），記 parse_ok=false 並在結尾印出數量。

用法：
  llm_label/identify_nodes.py nb3_scene0001 occb3_scene0001 stkb3_scene0001 [--root <eval root 名>]
"""
import argparse
import datetime
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "data" / "eval"
MODEL = "llava-hf/llama3-llava-next-8b-hf"
MAX_NEW = 120
CTX = 8192

INSTR = ("The {n} images above show the same single object from different camera viewpoints. "
         "In each image the object keeps its original colors and everything else is masked out in gray. "
         "Identify the object. Answer only with JSON: "
         '{{"name": "<short noun phrase>", "attributes": "<color, shape, material>"}}')


def build_prompt(n):
    views = "".join(f"View {k + 1}: <image>\n" for k in range(n))
    return ("<|start_header_id|>user<|end_header_id|>\n\n" + views + INSTR.format(n=n)
            + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


def parse(txt):
    i = txt.find("{")                         # raw_decode：支援 attributes 回成巢狀 dict
    if i < 0:
        return None
    try:
        j, _ = json.JSONDecoder().raw_decode(txt[i:])
    except json.JSONDecodeError:
        return None
    return j if isinstance(j, dict) and "name" in j else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--root", default="llm_label_gtsg_llava_next8b_top5")
    a = ap.parse_args()
    ROOT = EVAL / a.root
    for sc in a.scenes:                       # 先全部檢查，免得跑一半才撞
        if not (ROOT / sc / "node_views.json").is_file():
            raise FileNotFoundError(ROOT / sc / "node_views.json")
        if (ROOT / sc / "node_labels.json").exists():
            raise FileExistsError(f"{ROOT / sc / 'node_labels.json'} 已存在，不覆蓋")

    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.float16)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        MODEL, local_files_only=True, quantization_config=q, device_map="cuda:0")
    model.eval()
    print(f"loaded {MODEL} 4bit; GPU alloc {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

    n_bad = 0
    for sc in a.scenes:
        nv = json.loads((ROOT / sc / "node_views.json").read_text())
        out = []
        for node in nv["nodes"]:
            crops = [v["crop"] for v in node["views"] if v["selected"]]
            if not crops:
                raise ValueError(f"{sc} inst{node['node']}: 沒有任何裁切")
            ims = [Image.open(ROOT / sc / c).convert("RGB") for c in crops]
            prompt = build_prompt(len(ims))
            inp = proc(images=ims, text=prompt, return_tensors="pt").to("cuda:0", torch.float16)
            n_tok = int(inp["input_ids"].shape[1])
            if n_tok + MAX_NEW > CTX:
                raise ValueError(f"{sc} inst{node['node']}: {n_tok}+{MAX_NEW} > {CTX}")
            t0 = time.time()
            with torch.inference_mode():
                g = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
            txt = proc.decode(g[0, n_tok:], skip_special_tokens=True).strip()
            j = parse(txt)
            n_bad += j is None
            rec = dict(node=node["node"], crops=crops, n_images=len(ims), prompt_tokens=n_tok,
                       raw=txt, parsed=j, parse_ok=j is not None, sec=round(time.time() - t0, 2),
                       gt_name=node["gt_name"], gt_is_gex=node["gt_is_gex"])
            out.append(rec)
            print(f"{sc} node{node['node']} imgs={len(ims)} tok={n_tok} "
                  f"gt={node['gt_name']} -> {txt!r}", flush=True)
        res = dict(scene=sc, nodes=out, build_meta=dict(
            script="llm_label/identify_nodes.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
            model=MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"greedy, max_new_tokens={MAX_NEW}",
            prompt_template=build_prompt(0) + " (View k: <image> lines inserted, n=#images)",
            instruction=INSTR, input=f"{a.root}/<scene>/node_views.json (prep_gt_node_views.py)",
            node_views_meta=nv["build_meta"], transformers=__import__("transformers").__version__,
            gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
        (ROOT / sc / "node_labels.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"parse failures: {n_bad}")


if __name__ == "__main__":
    main()
