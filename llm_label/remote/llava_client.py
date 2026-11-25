"""llava_client.py — 本機呼叫遠端 llava_server（經 SSH 通道 127.0.0.1:8765；使用者 2026-11-10 LLaVA 改遠端跑）。
通道：ssh -i ~/.ssh/llava_tunnel -o IdentitiesOnly=yes -T -L 8765:127.0.0.1:8765 cho@<5090_IP>（受限金鑰，只能開此通道）。
"""
import json
import urllib.request

URL = "http://127.0.0.1:8765"


def info(timeout=10):
    with urllib.request.urlopen(URL + "/info", timeout=timeout) as r:
        return json.loads(r.read())


def generate(text, max_new_tokens, timeout=600):
    req = urllib.request.Request(URL + "/generate", data=json.dumps(dict(text=text, max_new_tokens=max_new_tokens)).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
