#!/usr/bin/env bash
# run_r7_v6.sh — R7：一句指令 → 拍照 → 轉換 → 感知＋規劃（容器）→ 一次確認 → 實機執行（SPEC_R7_one_command.md §16）。★ 新檔（2026-12-15）。＝run_r7_v5.sh，只把 session 換成 run_session_r7_v4.sh（move_group 就緒後斷言是支架模型，§17.8）。v5 說明：＝run_r7_v4.sh，只把 session 換成 run_session_r7_v3.sh（規劃 move_group 用實機相機＋支架模型，§17.5）。v4 說明：＝run_r7_v3.sh，只把 session 換成 run_session_r7_v2.sh（規劃 wrap 的場景圖來源斷言，§16.9）。v3 說明：＝run_r7_v2.sh，修：通道用了 -N（不開 session）→ 5090 authorized_keys 的 command=serve.sh 不會執行、Qwen 服務沒起來（3090 乾跑第 2 次 Connection refused）；改回既有通道指令的 -T，並等服務印 READY。v2 的修正（段名、rsplit）保留。在 3090 主機執行。
# 用法：UR_IP=<手臂 IP> LLM_HOST=<5090 帳號@主機> bash run_r7.sh "Put the <A> on the <B>." [--step] [--scale 2] [--from-session <runs/r5 下既有拍照名>] [--no-exec]
#   --from-session：跳過拍照，用已拍好的 session（乾跑／重跑用；物體被動過就不可用）。--no-exec：規劃印出後就結束（手臂不動）。
#   --step：執行時每段等 Enter（預設 --auto 段間不等）。IP 一律由環境變數帶入，本檔不含 IP。
# 段：0 前檢 → 1 拍照（real_r5_capture_v8，開始前它自己會等一次 Enter）→ 2 轉換（real_r6_to_pipeline_v4）→ 3 開 Qwen 通道
#     → 4 感知＋規劃（容器，e2e_session_r7）→ 關通道 → 5 印規劃、等一次 Enter → 6 執行（real_r7_exec）→ 7 report.json。
# 輸出：llm_label/real_robot/runs/r7/<名>/（console.log、report.json）；session 在 e2e_single_session_20261209/runs/<名>、轉換在 runs/<名>_in。
set -euo pipefail
[ "$(hostname)" = "neaf-3090" ] || { echo "不是 neaf-3090，停"; exit 1; }
INS="${1:?用法：bash run_r7.sh \"Put the <A> on the <B>.\" [選項]}"; shift
STEP=""; SCALE=2; FROM=""; NOEXEC=0
while [ $# -gt 0 ]; do case "$1" in
  --step) STEP="--step"; shift;; --scale) SCALE="$2"; shift 2;; --from-session) FROM="$2"; shift 2;; --no-exec) NOEXEC=1; shift;;
  *) echo "不認得的參數 $1"; exit 1;; esac; done
A=/home/cho/webots_program_arm; RR=$A/llm_label/real_robot; E=$A/llm_label/experiments/e2e_single_session_20261209
WVH=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3; SC=nb3_scene9002
NAME=r7_$(date +%Y%m%d_%H%M%S); OUT=$RR/runs/r7/$NAME; INP=$E/runs/${NAME}_in; RUN=$E/runs/$NAME
mkdir -p "$OUT"; exec > >(tee "$OUT/console.log") 2>&1
T0=$(date +%s); STAGES=""; TPID=""
mark() { STAGES="$STAGES$1=$(( $(date +%s) - T0 ))s;"; echo "== [$(( $(date +%s) - T0 )) s] $1"; }
report() {
  python3 - "$OUT/report.json" "$INS" "$NAME" "$STAGES" "$1" "$FROM" "$NOEXEC" "$STEP" "$RUN" "$INP" <<'PY'
import json, sys, glob, os
out, ins, name, stages, status, frm, noexec, step, run, inp = sys.argv[1:]
r = dict(script="llm_label/real_robot/r7/run_r7_v6.sh", spec="SPEC_R7_one_command.md §16", name=name, instruction=ins, status=status,
         from_session=frm or None, no_exec=noexec == "1", mode="step" if step else "auto",
         stages=dict(x.rsplit("=", 1) for x in stages.split(";") if x), session_run=run, inp_run=inp)
m = os.path.join(run, "session_meta.json")
if os.path.exists(m):
    r["plan"] = json.load(open(m)).get("plan")
ex = glob.glob(os.path.join(os.path.dirname(os.path.dirname(out)), "..", "r7exec", name, "run.json"))
if ex:
    e = json.load(open(ex[0])); r["exec"] = dict(ok=e.get("ok"), user_judgement=e.get("user_judgement"), error=e.get("error"), run_json=os.path.realpath(ex[0]))
open(out, "w").write(json.dumps(r, indent=1, ensure_ascii=False)); print("→", out)
PY
}
cleanup() { rc=$?; [ -n "$TPID" ] && kill "$TPID" 2>/dev/null && echo "Qwen 通道已關（pid $TPID）"; [ $rc -ne 0 ] && report "failed(rc=$rc)" || true; }
trap cleanup EXIT

mark "0_preflight"
python3 $RR/real_r7_task_inputs.py --parse "$INS"
for f in runs/r5/planned_paths_real_f1214b.json runs/r5/gripper_mask_open.png runs/r5/board_center_f1214b.json runs/calib/current_3090_f1214b.json; do
  [ -f "$RR/$f" ] || { echo "缺 $RR/$f，停"; exit 1; }; done
if [ -z "$FROM" ] || [ $NOEXEC -eq 0 ]; then [ -n "${UR_IP:-}" ] || { echo "要動手臂：請先設 UR_IP，停"; exit 1; }; fi
[ -n "${LLM_HOST:-}" ] || { echo "請先設 LLM_HOST（5090 帳號@主機），停"; exit 1; }
[ -n "$FROM" ] && { [ -d "$RR/runs/r5/$FROM" ] || { echo "沒有 runs/r5/$FROM，停"; exit 1; }; }
sudo -v
[ -z "$(sudo docker ps -q)" ] || { echo "已有容器在跑，停（不沿用）"; sudo docker ps; exit 1; }
if ss -ltn | grep -q '127.0.0.1:8765 '; then echo "8765 已被占用（別的通道？本機與 3090 不可同時開），停"; exit 1; fi

if [ -n "$FROM" ]; then SESS=$FROM; mark "1_capture_skipped_from_$FROM"; else
  mark "1_capture"; (cd $RR && python3 real_r5_capture_v8.py --session $NAME --plan runs/r5/planned_paths_real_f1214b.json); SESS=$NAME; fi
mark "2_convert"; (cd $RR && $WVH real_r6_to_pipeline_v4.py --session runs/r5/$SESS --gripper-mask runs/r5/gripper_mask_open.png --run $INP --scene $SC)

mark "3_tunnel"
ssh -i ~/.ssh/llava_tunnel -o IdentitiesOnly=yes -o ExitOnForwardFailure=yes -o BatchMode=yes -T -L 8765:127.0.0.1:8765 "$LLM_HOST" < /dev/null > "$OUT/tunnel.log" 2>&1 & TPID=$!
echo "等 5090 的 Qwen 服務印 READY（連線即啟動、斷線即關；紀錄 $OUT/tunnel.log）…"
for i in $(seq 600); do grep -q '^READY' "$OUT/tunnel.log" && break; kill -0 $TPID 2>/dev/null || { echo "通道或服務結束了，停："; cat "$OUT/tunnel.log"; exit 1; }; sleep 1; done
grep '^READY' "$OUT/tunnel.log" || { echo "600 s 內沒 READY，停："; tail -5 "$OUT/tunnel.log"; exit 1; }

mark "4_session"
bash $RR/r7/p2/real_r7_p2_docker_v2.sh bash -c "cd $E && bash run_session_r7_v4.sh $SC $INP $RUN --instruction $(printf %q "$INS")"
kill $TPID 2>/dev/null; wait $TPID 2>/dev/null || true; TPID=""; echo "Qwen 通道已關"

mark "5_plan_review"
PLAN_JSON=$(python3 - "$RUN" "$SC" <<'PY'
import json, sys
run, sc = sys.argv[1:]; m = json.load(open(f"{run}/session_meta.json")); p = m.get("plan") or {}
print("規劃：", json.dumps(p.get("final_plan"), ensure_ascii=False), file=sys.stderr)
print(f"輪數 {p.get('n_rounds')}、可執行 {p.get('executable')}、正確 {p.get('correct')}、ids {p.get('ids')}", file=sys.stderr)
if not (p.get("executable") and p.get("correct")):
    sys.exit("規劃不可執行或不正確，停")
print(f"{run}/data/eval/llm_label_plan_formal_pp_bbox_e2e/{sc}/{m['key'][:16]}.json")
PY
)
[ -f "$PLAN_JSON" ] || { echo "找不到規劃紀錄 $PLAN_JSON，停"; exit 1; }
if [ $NOEXEC -eq 1 ]; then mark "done_no_exec"; report "planned(no-exec)"; exit 0; fi
read -p ">>> 確認現場與上面的規劃，按 Enter 開始實機執行（${STEP:-auto}；Ctrl-C 取消、手臂不動）…" _

mark "6_exec"; (cd $RR && python3 real_r7_exec.py --plan "$PLAN_JSON" --meta $INP/r6_input_meta.json --session $NAME --scale $SCALE $STEP)
mark "7_done"; report "executed"
