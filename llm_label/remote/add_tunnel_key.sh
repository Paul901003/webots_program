#!/bin/bash
# add_tunnel_key.sh — 第 3 批：把專用金鑰 ~/.ssh/llava_tunnel.pub 以受限方式加入遠端 authorized_keys（在本機執行）。
#   bash /home/cho/webots_program_arm/llm_label/remote/add_tunnel_key.sh
# 先備份 authorized_keys → authorized_keys.bak_llava；只在檔尾加一行；已加過則不重複加。
# from="114.24.161.9"＝遠端看到的本機公開 IP（2026-11-10 實測 SSH_CLIENT）；若本機公開 IP 變了，通道會被拒，需改這行。
set -euo pipefail
R="${LLM_HOST:?需用指令傳入 LLM_HOST（如 cho@<IP>）}"
LINE="restrict,port-forwarding,permitopen=\"127.0.0.1:8765\",from=\"114.24.161.9\",command=\"/home/cho/llava_srv/serve.sh\" $(cat ~/.ssh/llava_tunnel.pub)"
echo "將加入：$LINE"
printf '%s\n' "$LINE" | ssh $R 'f=~/.ssh/authorized_keys; cp $f $f.bak_llava; L=$(cat);
  if grep -qF "llava-tunnel-only" $f; then echo "已存在，未重複加入"; else printf "%s\n" "$L" >> $f; echo "已加入"; fi;
  echo "authorized_keys 行數：$(wc -l < $f)（備份 $(wc -l < $f.bak_llava)）"'
