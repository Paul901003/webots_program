#!/home/cho/.pyenv/versions/llava/bin/python3
"""lm_server.py — 通用生成伺服器（使用者 2026-11-11「先做好換模型的準備」；llava_server.py 不改）。介面與 llava_server 相同，
讓規劃程式的多路平行共用同一張 GPU 上的一份模型：
  GET  /info     → {model, quant, torch, transformers, bitsandbytes, gpu, add_special_tokens}
  POST /generate {"text": <已包好 chat 格式的完整 prompt>, "max_new_tokens": int} → {"raw", "prompt_tokens", "out_tokens"}
模型載入：llava-hf/llama3-llava-next-8b-hf → LlavaNextForConditionalGeneration（tokenize add_special_tokens=True，同 llava_server）；
  其他純文字模型 → AutoModelForCausalLM＋AutoTokenizer（tokenize add_special_tokens=False，同 plan_llava_g12 非 LLaVA 分支：chat template 已含特殊 token）。
量化 bnb 4bit nf4 compute fp16；generate(do_sample=False, repetition_penalty=1.0)；decode(skip_special_tokens=True).strip()。
只監聽 127.0.0.1（--port，預設 8766）；單執行緒依序處理（多路請求排隊）。不讀寫任何檔案（模型由 HF 快取 local_files_only 載入）。
用法：remote/lm_server.py --model Qwen/Qwen2.5-14B-Instruct [--port 8766]
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig, LlavaNextForConditionalGeneration

LLAVA = "llava-hf/llama3-llava-next-8b-hf"
MAX_BODY = 2_000_000
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--port", type=int, default=8766)
a = ap.parse_args()
qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
if a.model == LLAVA:
    tok = AutoProcessor.from_pretrained(LLAVA, local_files_only=True).tokenizer
    model = LlavaNextForConditionalGeneration.from_pretrained(LLAVA, local_files_only=True, quantization_config=qc, device_map="cuda:0").eval()
    ADD = True
else:
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, quantization_config=qc, device_map="cuda:0").eval()
    ADD = False
INFO = dict(model=a.model, quant="bnb 4bit nf4, compute fp16", torch=torch.__version__, transformers=transformers.__version__,
            bitsandbytes=__import__("bitsandbytes").__version__, gpu=torch.cuda.get_device_name(0), add_special_tokens=ADD)


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self._send(200, INFO) if self.path == "/info" else self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/generate":
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_BODY:
            return self._send(400, {"error": "bad length"})
        req = json.loads(self.rfile.read(n))
        inp = tok(req["text"], return_tensors="pt", add_special_tokens=ADD).to("cuda:0")
        Lt = int(inp["input_ids"].shape[1])
        with torch.inference_mode():
            g = model.generate(**inp, max_new_tokens=int(req["max_new_tokens"]), do_sample=False, repetition_penalty=1.0)
        self._send(200, dict(raw=tok.decode(g[0, Lt:], skip_special_tokens=True).strip(), prompt_tokens=Lt, out_tokens=int(g.shape[1] - Lt)))

    def log_message(self, fmt, *args):
        pass


print("READY", json.dumps(INFO), flush=True)
HTTPServer(("127.0.0.1", a.port), H).serve_forever()
