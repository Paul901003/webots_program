#!/home/cho/.pyenv/versions/llava/bin/python3
"""identify_nodes_per_view.py — GT 場景圖節點語意辨識：每張遮罩裁切各推論一次（模型只載一次）

用途（2026-10-11，arm-ros2-capture 題目 Phase 2）：
  讀 prep_gt_node_views_all.py 產的 node_views.json + crops/，對每個節點的每張已選裁切
  各推論一次（1 張圖 / 次），輸出 JSON {"name", "attributes"}。不給候選名詞，不做彙總
  （彙總規則未定）。與 identify_nodes.py 的差別只在「1 圖 / 次」與 prompt 的張數措辭。

環境：pyenv `llava`（transformers 5.17）。模型：llava-hf/llama3-llava-next-8b-hf，bnb 4-bit nf4，
  greedy，max_new_tokens=MAX_NEW。prompt 手寫 llama3 格式。

輸入：data/eval/<--root>/<scene>/{node_views.json, crops/}（預設 llm_label_gtsg_llava_next8b_perview）
輸出：同目錄 node_labels.json（已存在則 raise）——每節點每視角一筆：crop、area、rank、原始輸出、
  解析結果、prompt token 數、耗時；build_meta 記 prompt 全文、模型、量化、GPU 峰值。
  JSON 解析失敗不 raise（屬模型輸出），記 parse_ok=false，結尾印數量。

用法：
  llm_label/identify_nodes_per_view.py nb3_scene0001 occb3_scene0001 stkb3_scene0001 [--root <名>]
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

INSTR = ("The image above shows a single object. "
         "The object keeps its original colors and everything else is masked out in gray. "
         "Identify the object. Answer only with JSON: "
         '{"name": "<short noun phrase>", "attributes": "<color, shape, material>"}')
PROMPT = ("<|start_header_id|>user<|end_header_id|>\n\n<image>\n" + INSTR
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
    ap.add_argument("--root", default="llm_label_gtsg_llava_next8b_perview")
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

    n_bad = n_all = 0
    for sc in a.scenes:
        nv = json.loads((ROOT / sc / "node_views.json").read_text())
        out = []
        for node in nv["nodes"]:
            sel = [v for v in node["views"] if v["selected"]]
            if not sel:
                raise ValueError(f"{sc} node{node['node']}: 沒有任何裁切")
            recs = []
            for v in sel:
                im = Image.open(ROOT / sc / v["crop"]).convert("RGB")
                inp = proc(images=[im], text=PROMPT, return_tensors="pt").to("cuda:0", torch.float16)
                n_tok = int(inp["input_ids"].shape[1])
                if n_tok + MAX_NEW > CTX:
                    raise ValueError(f"{sc} node{node['node']} {v['view']}: {n_tok}+{MAX_NEW} > {CTX}")
                t0 = time.time()
                with torch.inference_mode():
                    g = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
                txt = proc.decode(g[0, n_tok:], skip_special_tokens=True).strip()
                j = parse(txt)
                n_bad += j is None; n_all += 1
                recs.append(dict(view=v["view"], crop=v["crop"], area=v["area"], rank=v["rank"],
                                 prompt_tokens=n_tok, raw=txt, parsed=j, parse_ok=j is not None,
                                 sec=round(time.time() - t0, 2)))
                print(f"{sc} node{node['node']} {node['gt_name']} {v['view']} area={v['area']} "
                      f"-> {(j or {}).get('name', txt)!r}", flush=True)
            out.append(dict(node=node["node"], gt_name=node["gt_name"], gt_is_gex=node["gt_is_gex"],
                            n_views=len(recs), per_view=recs))
        res = dict(scene=sc, nodes=out, build_meta=dict(
            script="llm_label/identify_nodes_per_view.py",
            built=datetime.datetime.now().isoformat(timespec="seconds"),
            model=MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"greedy, max_new_tokens={MAX_NEW}",
            prompt=PROMPT, input=f"{a.root}/<scene>/node_views.json (prep_gt_node_views_all.py)",
            node_views_meta=nv["build_meta"], transformers=__import__("transformers").__version__,
            gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
        (ROOT / sc / "node_labels.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"inferences: {n_all}  parse failures: {n_bad}")


if __name__ == "__main__":
    main()
