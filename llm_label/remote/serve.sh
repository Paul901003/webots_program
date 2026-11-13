#!/bin/bash
# serve.sh — authorized_keys 的 command=（專用金鑰 llava_tunnel 連入時唯一會執行的程式）。
# 啟動 llava_server.py（前景）；SSH 連線斷開＝服務結束。同時只允許一個（flock）。
# PY＝同目錄 venv（setup_remote.sh 建立：torch cu128＋transformers 5.17.0／bitsandbytes 0.50.2 等，版本同本機 llava env，torch 除外）。
PY="$(cd "$(dirname "$0")" && pwd)/venv/bin/python3"
DIR="$(cd "$(dirname "$0")" && pwd)"
exec 9>"$DIR/.lock"
flock -n 9 || { echo "llava_server 已在執行"; exit 1; }
exec "$PY" "$DIR/llava_server.py"
