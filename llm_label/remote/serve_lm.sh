#!/bin/bash
# serve_lm.sh — 取代遠端 ~/llava_srv/serve.sh（authorized_keys 的 command= 仍指向 serve.sh；使用者 2026-11-11「qwen也要用遠端跑」）。
# 依 ~/llava_srv/model.txt 選模型（只允許下列清單；檔案不存在＝LLaVA，行為同原 serve.sh）。同時只允許一個（flock）。埠固定 127.0.0.1:8765
# （authorized_keys permitopen 只開這個埠）。
#   llava-hf/llama3-llava-next-8b-hf → llava_server.py（原服務，不變）
#   Qwen/Qwen2.5-14B-Instruct        → lm_server.py --model Qwen/Qwen2.5-14B-Instruct --port 8765
# 換模型：用主金鑰登入遠端改 model.txt，再重開通道。
DIR="$(cd "$(dirname "$0")" && pwd)"
PY="$DIR/venv/bin/python3"
exec 9>"$DIR/.lock"
flock -n 9 || { echo "llava_server 已在執行"; exit 1; }
M="$(cat "$DIR/model.txt" 2>/dev/null || echo llava-hf/llama3-llava-next-8b-hf)"
case "$M" in
  llava-hf/llama3-llava-next-8b-hf) exec "$PY" "$DIR/llava_server.py" ;;
  Qwen/Qwen2.5-14B-Instruct)        exec "$PY" "$DIR/lm_server.py" --model "$M" --port 8765 ;;
  *) echo "不允許的模型：$M"; exit 1 ;;
esac
