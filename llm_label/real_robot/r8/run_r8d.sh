#!/usr/bin/env bash
# run_r8d.sh — ＝run_r8c.sh，差別（SPEC_R8c_home_return.md §7，使用者 12-16「好」）：★ 新檔（2026-12-16），run_r8c.sh 不動。
#   (1) RViz（rviz_live_inner.sh）在 Enter #1 時就開，實例／規劃／回家路徑檔案出現即補上；拿掉 sleep 5。
#   (2) session 換 r8d：規劃程序第 0 s 預熱、規劃完常駐（move_group 一起）；本腳本等 plan_ready.json 往下，不等容器結束。
#   (3) 分割圖在背景畫、畫完即開 eog（不擋規劃印出）。(4) 執行換 real_r8_exec_v3.py（失敗 → 人工處理 → 常駐規劃程序回家）。
#   (13) session 換 run_session_r8j.sh（9_merge_bbox 改用既有 12-10 長框加速版，結果不變，§7.17）。
#   (12) session 換 run_session_r8i.sh（6_sem_cluster／7_graph 遮罩重疊改多格編號，結果不變，§7.16）。
#   (11) session 換 run_session_r8h.sh（7_graph／9_merge_bbox 加速、規劃參數檢查預先做、SAM／MVS 背景關；結果不變，§7.15）。
#   (10) Ctrl-C／TERM 改明確 exit 130／143，清理才看得到非 0 並寫 report.json（§7.14）。
#   (9) session 換 run_session_r8g.sh（6_sem_cluster 加速、結果不變，§7.13）。
#   (8) RViz 換 rviz_live_inner_v3.sh（log 加時間）；分割圖：第 0 s 背景等步驟 11 → 先開實例編號版，規劃完再換完整版（viz_seg_grid_v2，§7.12）。
#   (7) session 換 run_session_r8f.sh（move_group 關閉直接 SIGKILL，§7.11）；清理：先印「清理中」、tee 不理 Ctrl-C、寫 session_stop 後先關 RViz 再等 session（§7.11）。
#   (6) session 換 run_session_r8e.sh（＝r8d，SAM／MVS 用完即關，SPEC §7.9）；清理開頭 set +e（SPEC §7.8）；RViz 換 rviz_live_inner_v2.sh。
#   (5) 清理：寫 session_stop 等容器自己結束（≤30 s，否則 docker stop），最後檢查 8765／move_group／容器有無殘留。
# 原說明：
# run_r8c.sh — ＝run_r8b_v3.sh，差別（SPEC_R8c_home_return.md；使用者 12-16 定案）：★ 新檔（2026-12-16），run_r8b_v3.sh 不動。
#   (1) session 換 run_session_r8c.sh（規劃起點＝拍照 HOME、每個可執行計畫多算回拍照 HOME 路徑 check_o.home；REAL_HOME_DEG 取 planned_paths_real_f1214b.json metadata.home_deg）
#   (5) 清理（trap EXIT）一開始忽略 Ctrl-C、第一步先關 Qwen 通道（原本最後才關；清理中 docker stop 等待時再按 Ctrl-C → 清理中斷、通道殘留，本機 trap_test 重現）
#   (4) --from-session 不再每 13 s 餵一張（無依據），改一次全部複製；乾跑只驗功能，時間不記不比
#   (2) Enter #2 閘門多 home.ok，並印出回家路徑點數／時長  (3) 執行換 real_r8_exec_v2.py（常開連線讀關節、不走模擬 HOME、成功走回家段、失敗 stopj 後交人工＋real_moveit_home.py）
# 原說明：
# run_r8b_v3.sh — ＝run_r8b_v2.sh，唯一差別：拍照改 real_r5_capture_v10.py（常開連線讀關節，SPEC_R8b §8；3090 --test v10test1：home→2 多出 6.61→0.77 s）。★ 新檔（2026-12-16），v2 不動。
# 原說明：run_r8b_v2.sh — ＝run_r8b.sh 修兩處（SPEC_R8b §6；3090 乾跑 r8_20261216_005408）：(1) 4_session_done 後 kill 已結束的 READY 監看程序回傳非 0 → set -e 無聲退出 → 改 || true（同段 kill 通道、grep 摘要一併加）；
#   (2) 背景程序啟動後終端換行亂（成因未查）→ Enter #1 起背景每 1 s 還原 stty，結束時停。★ 新檔（2026-12-16），run_r8b.sh 不動。
# 原說明：run_r8b.sh — SPEC_R8b_overlap_timeline.md §2.3。★ 新檔（2026-12-16）。＝run_r8_v3.sh，差別：Enter #1 後「拍照（前景）／逐張轉換 v5／Qwen 通道／容器 session_r8b」同時啟動；
#   計時 T0＝Enter #1，machine_total_s＝T0 到規劃印出；Enter #2 等待、顯示、最後判定另記 user_wait_s，不算進去。
#   --from-session：不動手臂，改由「餵照片」每 13 s 把舊 session 的一張複製進新拍照目錄（模擬邊拍邊到；乾跑用）。
# 原說明（v3）：run_r8_v3.sh — ＝run_r8_v2.sh 只加終端機設定還原（SPEC_R8 §7.6）：3090 乾跑 v2 在開顯示後輸出變階梯狀（換行不回行首）→ 開始時存 stty -g，開完顯示等 5 s 後還原、結束時再還原。哪個背景程式改的未查（待驗證）。★ 新檔（2026-12-16），v2 不動。
# 原說明（v2）：run_r8_v2.sh — ＝run_r8.sh 修兩處（SPEC_R8 §7.5；3090 乾跑 r8_20261216_000906）：(1) Enter #2 閘門：goal 無解時不看 check_o.feasible（佔位目標恆 False），改看本輪 executable＋有軌跡（同規劃程式 :257/:260、real_r8_exec）；
#   (2) 分割圖：cv2 視窗在 3090 報 NULL guiReceiver → 改為先存 PNG 再用 eog 開。★ 新檔（2026-12-16），run_r8.sh 不動。
# 原說明（v1）：run_r8.sh — R8 主程式（SPEC_R8_task_menu_viz.md §1 時間軸）。★ 新檔（2026-12-15）。骨架＝r7/run_r7_v6.sh（r7 不動），差別：
#   題目改為選單（real_r8_task_inputs --menu，5 類）或 --spec；Enter #1 在拍照前（拍照改 real_r5_capture_v9，不再自己等 Enter）；
#   session 換 run_session_r8.sh（--task-spec）；規劃後開兩個顯示（分割圖 viz_seg_grid、RViz 容器 rviz_show_inner），終端印 §4.3；
#   Enter #2 閘門＝goal 有解要「可執行且正確」、goal 無解（描述型解不出唯一物體）只要「可執行」（同 real_r8_exec）；執行改 real_r8_exec。
# 在 3090 主機執行；開始前使用者先 xhost +local:，結束後 xhost -local:。
# 用法：UR_IP=<手臂 IP> LLM_HOST=<5090 帳號@主機> bash r8/run_r8b.sh [--spec <規格.json>] [--step] [--scale 2] [--from-session <runs/r5 下既有拍照名>] [--no-exec]
#   --spec：不跑選單，直接用已寫好的規格（乾跑用）。--from-session：不動手臂，舊照片每 13 s 餵 1 張。--no-exec：顯示＋印規劃後就結束（手臂不動）。IP 一律由環境變數帶入。
# 輸出：llm_label/real_robot/runs/r8/<名>/（console.log、task_spec.json、seg_grid.png、tunnel.log、report.json）；session 在 e2e_single_session_20261209/runs/<名>、轉換在 runs/<名>_in。
set -euo pipefail
[ "$(hostname)" = "neaf-3090" ] || { echo "不是 neaf-3090，停"; exit 1; }
STEP=""; SCALE=2; FROM=""; NOEXEC=0; SPECIN=""
while [ $# -gt 0 ]; do case "$1" in
  --spec) SPECIN="$2"; shift 2;; --step) STEP="--step"; shift;; --scale) SCALE="$2"; shift 2;; --from-session) FROM="$2"; shift 2;; --no-exec) NOEXEC=1; shift;;
  *) echo "不認得的參數 $1"; exit 1;; esac; done
A=/home/cho/webots_program_arm; RR=$A/llm_label/real_robot; E=$A/llm_label/experiments/e2e_single_session_20261209
WVH=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3; SC=nb3_scene9002
NAME=r8_$(date +%Y%m%d_%H%M%S); OUT=$RR/runs/r8/$NAME; INP=$E/runs/${NAME}_in; RUN=$E/runs/$NAME; RVIZ=r8rviz_$NAME
mkdir -p "$OUT"; exec > >(trap '' INT TERM; exec tee "$OUT/console.log") 2>&1   # tee 不理 Ctrl-C：清理的輸出才看得到、才進 console.log（SPEC §7.11）
TTY0=$(stty -g 2>/dev/null || true); T0=$(date +%s); STAGES=""; TPID=""; SPID=""; SPID0=""; RVON=0; INS=""; VPID=""; FPID=""; WPID=""; GPID=""; SON=0; MACHINE=""; UWAIT=""; SESS_C=r8bsess_$NAME
mark() { STAGES="$STAGES$1=$(( $(date +%s) - T0 ))s;"; echo "== [$(( $(date +%s) - T0 )) s] $1"; }
report() {
  python3 - "$OUT/report.json" "$INS" "$NAME" "$STAGES" "$1" "$FROM" "$NOEXEC" "$STEP" "$RUN" "$INP" "$OUT" "$MACHINE" "$UWAIT" <<'PY'
import json, sys, os
out, ins, name, stages, status, frm, noexec, step, run, inp, od, machine, uwait = sys.argv[1:]
r = dict(script="llm_label/real_robot/r8/run_r8d.sh", spec="SPEC_R8c_home_return.md §7", name=name, instruction=ins, status=status,
         from_session=frm or None, no_exec=noexec == "1", mode="step" if step else "auto",
         stages=dict(x.rsplit("=", 1) for x in stages.split(";") if x), session_run=run, inp_run=inp,
         timing="stages＝從 Enter #1 起累計秒；machine_total_s＝Enter #1 到規劃印出；user_wait_s＝Enter #2 前等待＋顯示（不算機器時間）",
         machine_total_s=float(machine) if machine else None, user_wait_s=float(uwait) if uwait else None)
ts = os.path.join(od, "task_spec.json")
if os.path.exists(ts):
    r["task_spec"] = json.load(open(ts))
m = os.path.join(run, "session_meta.json")
if os.path.exists(m):
    r["plan"] = json.load(open(m)).get("plan")
if os.path.exists(os.path.join(od, "seg_grid.png")):
    r["seg_grid"] = os.path.join(od, "seg_grid.png")
ex = os.path.join(os.path.dirname(os.path.dirname(od)), "r8exec", name, "run.json")
if os.path.exists(ex):
    e = json.load(open(ex)); r["exec"] = dict(ok=e.get("ok"), user_judgement=e.get("user_judgement"), error=e.get("error"), run_json=ex)
open(out, "w").write(json.dumps(r, indent=1, ensure_ascii=False)); print("→", out)
PY
}
close_viz() {
  for p in $SPID0 $SPID; do pkill -P "$p" 2>/dev/null; done   # 分割圖還在畫（python 子程序）時一併關
  [ -n "$SPID0" ] && kill "$SPID0" 2>/dev/null; SPID0=""
  [ -n "$SPID" ] && kill "$SPID" 2>/dev/null && echo "分割圖視窗已關（eog pid $SPID）"; SPID=""
  [ $RVON -eq 1 ] && sudo docker stop -t 5 "$RVIZ" > /dev/null 2>&1 && echo "RViz 容器已關（$RVIZ）"; RVON=0
}
cleanup() { rc=$?; set +e; trap '' INT TERM; echo "== 清理中（關 Qwen 通道、RViz、session，約數秒），請勿再按 Ctrl-C…";   # set +e：清理中任一 kill 目標已不在（回傳非 0）時，set -e 會讓清理中途結束（本機重現 12-16）
  [ -n "$TPID" ] && kill "$TPID" 2>/dev/null && echo "Qwen 通道已關（pid $TPID）"; TPID=""; [ -n "$GPID" ] && kill "$GPID" 2>/dev/null; [ -n "$TTY0" ] && stty "$TTY0" 2>/dev/null; for p in $FPID $VPID $WPID; do kill "$p" 2>/dev/null; done; [ $SON -eq 1 ] && touch "$RUN/session_stop" 2>/dev/null; close_viz || true; [ $SON -eq 1 ] && { for i in $(seq 60); do kill -0 $DPID 2>/dev/null || break; sleep 0.5; done; kill -0 $DPID 2>/dev/null && sudo docker stop -t 10 "$SESS_C" > /dev/null 2>&1; echo "session 容器已關（$SESS_C：規劃程序、move_group）"; SON=0; }; [ -n "$TPID" ] && kill "$TPID" 2>/dev/null && echo "Qwen 通道已關（pid $TPID）"; close_viz || true; leftover; [ $rc -ne 0 ] && report "failed(rc=$rc)" || true; }
leftover() { L=""; ps -eo args | grep -v grep | grep -qE "viz_seg_grid_v2.py $RUN|eog $OUT/" && L="$L 分割圖程序仍在；"; ss -ltn 2>/dev/null | grep -q ':8765 ' && L="$L 8765 仍有人聽；"; pgrep -x move_group > /dev/null && L="$L move_group 仍在；"; for c in "$SESS_C" "$RVIZ"; do sudo docker ps -q -f name="^$c$" 2>/dev/null | grep -q . && L="$L 容器 $c 仍在；"; done; [ -n "$L" ] && echo "!!! 殘留：$L" || echo "殘留檢查：無（8765、move_group、容器）"; }
trap cleanup EXIT
trap 'exit 130' INT; trap 'exit 143' TERM   # 不加的話 Ctrl-C 後 EXIT 陷阱看到 rc=0 → 不寫 report.json（§7.14 實測）

mark "0_preflight"
for f in runs/r5/planned_paths_real_f1214b.json runs/r5/gripper_mask_open.png runs/r5/board_center_f1214b.json runs/calib/current_3090_f1214b.json; do
  [ -f "$RR/$f" ] || { echo "缺 $RR/$f，停"; exit 1; }; done
if [ -z "$FROM" ] || [ $NOEXEC -eq 0 ]; then [ -n "${UR_IP:-}" ] || { echo "要動手臂：請先設 UR_IP，停"; exit 1; }; fi
[ -n "${LLM_HOST:-}" ] || { echo "請先設 LLM_HOST（5090 帳號@主機），停"; exit 1; }
[ -n "$FROM" ] && { [ -d "$RR/runs/r5/$FROM" ] || { echo "沒有 runs/r5/$FROM，停"; exit 1; }; }
[ -n "${DISPLAY:-}" ] || { echo "沒有 DISPLAY（顯示要開在 3090 螢幕），停"; exit 1; }
command -v eog > /dev/null || { echo "沒有 eog（開分割圖用），停"; exit 1; }
xhost | grep -q "^LOCAL:" || { echo "X 尚未允許本機容器連線：請先執行 xhost +local:（結束後 xhost -local:），停"; exit 1; }
sudo -v
[ -z "$(sudo docker ps -q)" ] || { echo "已有容器在跑，停（不沿用）"; sudo docker ps; exit 1; }
if ss -ltn | grep -q '127.0.0.1:8765 '; then echo "8765 已被占用（別的通道？本機與 3090 不可同時開），停"; exit 1; fi

mark "1_task"
if [ -n "$SPECIN" ]; then cp "$SPECIN" "$OUT/task_spec.json"; else python3 $RR/real_r8_task_inputs.py --menu "$OUT/task_spec.json"; fi
INS=$(python3 $RR/real_r8_task_inputs.py --spec "$OUT/task_spec.json")
echo "指令：$INS"
read -p ">>> Enter #1：確認指令正確、桌面周圍淨空、手放急停，按 Enter 開始（之後拍照→感知→規劃全自動；Ctrl-C 取消）…" _
sudo -v   # 背景容器要用 sudo；選單太久 sudo 逾時就在這裡重問（不能在背景問）
T0=$(date +%s); STAGES=""; mark "0_enter1"
[ -n "$TTY0" ] && { ( while :; do stty "$TTY0" 2>/dev/null; sleep 1; done ) & GPID=$!; }   # 終端設定守護（每 1 s 還原）
# ── 同時啟動：通道、逐張轉換、session 容器（背景）；拍照（前景）──
ssh -i ~/.ssh/llava_tunnel -o IdentitiesOnly=yes -o ExitOnForwardFailure=yes -o BatchMode=yes -T -L 8765:127.0.0.1:8765 "$LLM_HOST" < /dev/null > "$OUT/tunnel.log" 2>&1 & TPID=$!
( for i in $(seq 600); do grep -q '^READY' "$OUT/tunnel.log" && { touch "$OUT/llm_ready"; echo "== [$(( $(date +%s) - T0 )) s] Qwen READY"; exit 0; }; kill -0 $TPID 2>/dev/null || { echo "Qwen 通道結束了（見 $OUT/tunnel.log）"; exit 1; }; sleep 1; done; echo "600 s 內沒 READY" ) & WPID=$!
CAPDIR=$RR/runs/r5/$NAME
HOMEJ=$(python3 -c "import json;print(json.dumps(json.load(open('$RR/runs/r5/planned_paths_real_f1214b.json'))['metadata']['home_deg']))"); echo "拍照 HOME（規劃起點與回家終點）：$HOMEJ"
(cd $RR && $WVH real_r6_to_pipeline_v5.py --session $CAPDIR --plan runs/r5/planned_paths_real_f1214b.json --gripper-mask runs/r5/gripper_mask_open.png --run $INP --scene $SC) > "$OUT/convert.log" 2>&1 & VPID=$!
DOCKER_NAME=$SESS_C bash $RR/r7/p2/real_r7_p2_docker_v3.sh bash -c "cd $E && bash run_session_r8j.sh '$HOMEJ' $SC $INP $RUN --task-spec $OUT/task_spec.json --llm-ready $OUT/llm_ready" < /dev/null > "$OUT/session.log" 2>&1 & DPID=$!; SON=1
DOCKER_NAME=$RVIZ bash $RR/r7/p2/real_r7_p2_docker_v3.sh bash $RR/r8/rviz_live_inner_v3.sh "$RUN" "$HOMEJ" < /dev/null > "$OUT/rviz.log" 2>&1 & RVON=1
( $WVH $RR/r8/viz_seg_grid_v2.py "$RUN" --pre --out "$OUT/seg_grid_pre.png" < /dev/null > "$OUT/seg_grid_pre.log" 2>&1 && exec eog "$OUT/seg_grid_pre.png" < /dev/null > /dev/null 2>&1 ) & SPID0=$!   # 實例編號版：步驟 11 一完成就畫（§7.12）
mark "1_parallel_started"
if [ -n "$FROM" ]; then
  echo "（--from-session $FROM：不動手臂，舊照片一次全部複製到 $CAPDIR；乾跑只驗功能，時間不具意義）"
  mkdir "$CAPDIR"; for j in $RR/runs/r5/$FROM/view_*.json; do b=${j%.json}; cp "$b.png" "$CAPDIR/"; cp "$j" "$CAPDIR/"; echo "   餵 $(basename $b)"; done
else
  (cd $RR && python3 real_r5_capture_v10.py --session $NAME --plan runs/r5/planned_paths_real_f1214b.json)
fi
mark "2_capture_done"
wait $VPID || { echo "逐張轉換失敗："; tail -5 "$OUT/convert.log"; exit 1; }; VPID=""; mark "3_convert_done"
echo "等 session（感知＋規劃；紀錄 $OUT/session.log）…"
while [ ! -e "$RUN/plan_ready.json" ]; do kill -0 $DPID 2>/dev/null || { echo "session 失敗："; tail -20 "$OUT/session.log"; exit 1; }; sleep 0.2; done; mark "4_plan_ready"
kill $TPID 2>/dev/null || true; wait $TPID 2>/dev/null || true; TPID=""; kill $WPID 2>/dev/null || true; WPID=""; echo "Qwen 通道已關"
grep -E "sam_sent|sam_all_done|inputs_ready|llm_ready_seen|plan_go|plan_done" "$OUT/session.log" | cut -c1-80 | tail -6 || true

mark "6_show"
( $WVH $RR/r8/viz_seg_grid_v2.py "$RUN" --out "$OUT/seg_grid.png" < /dev/null > "$OUT/seg_grid.log" 2>&1 && { kill $SPID0 2>/dev/null; exec eog "$OUT/seg_grid.png" < /dev/null > /dev/null 2>&1; } ) & SPID=$!   # 完整版畫好才換掉實例編號版
[ -n "$TTY0" ] && stty "$TTY0" 2>/dev/null || true
PLAN_JSON=$(python3 - "$RUN" "$SC" <<'PY'
import json, sys
run, sc = sys.argv[1:]; m = json.load(open(f"{run}/session_meta.json"))
pj = f"{run}/data/eval/llm_label_plan_formal_pp_bbox_e2e/{sc}/{m['key'][:16]}.json"; R = json.load(open(pj))["task"]; ids = R["ids"]
e = lambda *x: print(*x, file=sys.stderr)
e(f"\n指令：{R['instruction']}（類型 {R['type']}）")
e("LLM 看到的場景圖：\n" + R["scene_graph_text"])
for i, r in enumerate(R["rounds"]):
    e(f"第 {i + 1} 輪：{json.dumps(r['plan'], ensure_ascii=False)}  可執行={r['executable']}" + (f"  回饋：{r['feedback']}" if r.get("feedback") else ""))
gp = R.get("goal_pred")
e(f"目標判定：{R['goal_status']}；" + (f"要搬={ids[gp[0]]}、放到={ids[gp[1]]}" if gp else "解不出唯一物體（照正式規則：第一個可執行計畫即停，對錯由你判）"))
e(f"結果：stage={R['stage']}、輪數 {R['n_rounds']}、可執行 {R['executable']}、正確 {R['correct'] if gp else '無法判定'}")
co = R["rounds"][-1]["check_o"]
hm = co.get("home") or {}
e("回拍照 HOME 路徑：" + (f"有（{len(hm['traj'][0]['points'])} 點、{hm['traj'][0]['times'][-1]:.1f} s）" if hm.get("ok") else f"沒有（{ {k: v for k, v in hm.items() if k != 'traj'} }）→ 不執行"))
ok = R["executable"] and R["rounds"][-1]["executable"] and co.get("trajectory") and ((R["correct"] and co["feasible"]) if gp else True) and hm.get("ok")
print(pj if ok else "NOEXEC")
PY
)
MACHINE=$(( $(date +%s) - T0 )); TW=$(date +%s); echo "== 機器時間（Enter #1 → 規劃印出）：$MACHINE s"
if [ "$PLAN_JSON" = "NOEXEC" ]; then echo "規劃不符執行條件，不執行（手臂不動）；顯示留著看，按 Enter 關閉…"; read -r _; UWAIT=$(( $(date +%s) - TW )); mark "done_not_executable"; close_viz; report "planned(not-executable)"; exit 0; fi
if [ $NOEXEC -eq 1 ]; then read -p "（--no-exec）看完顯示按 Enter 關閉…" _; UWAIT=$(( $(date +%s) - TW )); mark "done_no_exec"; close_viz; report "planned(no-exec)"; exit 0; fi
read -p ">>> Enter #2：看完分割圖／RViz／規劃，按 Enter 開始實機執行（${STEP:-auto}；Ctrl-C 取消、手臂不動）…" _
UWAIT=$(( $(date +%s) - TW ))

mark "7_exec"; (cd $RR && python3 real_r8_exec_v4.py --plan "$PLAN_JSON" --meta $INP/r6_input_meta.json --session $NAME --run $RUN --scale $SCALE $STEP)
mark "8_done"; close_viz; report "executed"
