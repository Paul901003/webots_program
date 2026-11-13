#!/usr/bin/env python3
"""llava_server.py — 遠端只跑 LLaVA 生成（使用者 2026-11-10：LLaVA 改在遠端 $LLM_HOST 跑，本機跑規劃迴圈＋檢查器）。
只監聽 127.0.0.1:8765（本機經 SSH 通道 -L 連入；遠端不對外開埠）。不讀寫任何檔案（模型由 HF 快取載入）。
模型／量化／解碼與 plan_llava_g17.py 相同：llava-hf/llama3-llava-next-8b-hf，local_files_only，bnb 4bit nf4 compute fp16，
generate(max_new_tokens, do_sample=False, repetition_penalty=1.0)；tokenizer(text, add_special_tokens=True)；decode(skip_special_tokens=True).strip()。
介面：
  GET  /info     → {model, quant, torch, transformers, bitsandbytes, gpu}
  POST /generate {"text": <chat 包裝後的完整 prompt>, "max_new_tokens": int}
                 → {"raw", "prompt_tokens", "out_tokens"}
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
import transformers
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

MODEL = "llava-hf/llama3-llava-next-8b-hf"
HOST, PORT = "127.0.0.1", 8765
MAX_BODY = 2_000_000

tok = AutoProcessor.from_pretrained(MODEL, local_files_only=True).tokenizer
qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
model = LlavaNextForConditionalGeneration.from_pretrained(MODEL, local_files_only=True, quantization_config=qc, device_map="cuda:0").eval()
INFO = dict(model=MODEL, quant="bnb 4bit nf4, compute fp16", torch=torch.__version__, transformers=transformers.__version__,
            bitsandbytes=__import__("bitsandbytes").__version__, gpu=torch.cuda.get_device_name(0))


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
        inp = tok(req["text"], return_tensors="pt", add_special_tokens=True).to("cuda:0")
        Lt = int(inp["input_ids"].shape[1])
        with torch.inference_mode():
            g = model.generate(**inp, max_new_tokens=int(req["max_new_tokens"]), do_sample=False, repetition_penalty=1.0)
        self._send(200, dict(raw=tok.decode(g[0, Lt:], skip_special_tokens=True).strip(), prompt_tokens=Lt, out_tokens=int(g.shape[1] - Lt)))

    def log_message(self, fmt, *args):
        pass


print("READY", json.dumps(INFO), flush=True)
HTTPServer((HOST, PORT), H).serve_forever()
