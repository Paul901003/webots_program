#!/bin/bash
# serve_lm_v2.sh — serve_lm.sh 的新版（★ 新檔，serve_lm.sh 不動）：SSH 斷線就把伺服器一起關掉（使用者 2026-11-19「改」）。
# 安裝方式：複製成遠端 ~/llava_srv/serve.sh（authorized_keys 的 command= 指向它）；舊檔先備份。
# 與 serve_lm.sh 相同：依 ~/llava_srv/model.txt 選模型（只允許下列清單；不存在＝LLaVA）、同時只允許一個（flock）、埠 127.0.0.1:8765。
#   llava-hf/llama3-llava-next-8b-hf → llava_server.py
#   Qwen/Qwen2.5-14B-Instruct        → lm_server.py --model Qwen/Qwen2.5-14B-Instruct --port 8765
# 唯一差別：不再 exec 伺服器，改成背景啟動，並盯著這條 SSH 連線的 sshd 程序：
#   sshd 程序消失（斷線）→ 關掉伺服器（先 TERM，10 s 內沒結束再 KILL）；伺服器自己結束 → 本腳本也結束。
#   原因：通道用 -T（無 tty），斷線時伺服器收不到 SIGHUP，舊版 exec 後會一直留著佔 GPU（2026-11-19 使用者發現）。
# 紀錄：每次啟動／關閉寫一行到 ~/llava_srv/serve_v2.log（時間、模型、PID、原因）。
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
PY="$DIR/venv/bin/python3"
LOG="$DIR/serve_v2.log"
exec 9>"$DIR/.lock"
flock -n 9 || { echo "llava_server 已在執行"; exit 1; }
M="$(cat "$DIR/model.txt" 2>/dev/null || echo llava-hf/llama3-llava-next-8b-hf)"
case "$M" in
  llava-hf/llama3-llava-next-8b-hf) ARGS=("$DIR/llava_server.py") ;;
  Qwen/Qwen2.5-14B-Instruct)        ARGS=("$DIR/lm_server.py" --model "$M" --port 8765) ;;
  *) echo "不允許的模型：$M"; exit 1 ;;
esac

# 找這條連線的 sshd 程序（往上找最近一個名稱以 sshd 開頭的祖先；OpenSSH 新版叫 sshd-session）
p=$$; SSHD=""
while [ "$p" -gt 1 ]; do
  p="$(ps -o ppid= -p "$p" | tr -d ' ')"
  [ -n "$p" ] || break
  case "$(ps -o comm= -p "$p")" in sshd*) SSHD="$p"; break ;; esac
done
[ -n "$SSHD" ] || { echo "找不到 sshd 父程序，不啟動"; exit 1; }

"$PY" "${ARGS[@]}" &
SRV=$!
echo "$(date '+%F %T') start model=$M server_pid=$SRV sshd_pid=$SSHD" >> "$LOG"

REASON="unknown"
stop() {
  if kill -0 "$SRV" 2>/dev/null; then
    kill "$SRV" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$SRV" 2>/dev/null || break; sleep 0.5; done
    kill -0 "$SRV" 2>/dev/null && { kill -9 "$SRV" 2>/dev/null; REASON="$REASON+KILL"; }
  fi
  echo "$(date '+%F %T') stop server_pid=$SRV reason=$REASON" >> "$LOG"
}
trap stop EXIT
trap 'REASON=signal; exit 0' HUP INT TERM

while true; do
  kill -0 "$SSHD" 2>/dev/null || { REASON=ssh_closed; break; }
  kill -0 "$SRV" 2>/dev/null || { REASON=server_exited; break; }
  sleep 5
done
