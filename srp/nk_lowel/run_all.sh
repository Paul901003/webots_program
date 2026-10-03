#!/bin/bash
# run_all.sh — NONKINEMATIC 低仰角診斷實驗的全量管線(拍攝層 + 處理層同時跑)。
#
# ★★★ 本實驗使用【不符合機器人學】的視角(el20 經 A-2 驗證 0/1 通過;az90/az270 在
#   已驗證方位角範圍 105-255 之外;world 無手臂夾爪)。僅供驗證「低仰角影像不足是否為
#   矮堆疊物分不開的原因」,不可用於需要可部署性的結論。★★★
#
# 母體:srp/nk_lowel/scenes_298.txt(298 場,含上物<3cm 的 GT on 對;185 場 baseline 有失敗)
# 兩組視角(各 13 個,只差最低一圈):
#   el20 = el20/45/60 × az90/135/225/270 + el90   ← 測試組
#   el30 = el30/45/60 × az90/135/225/270 + el90   ← 對照組(隔離「最低仰角」這個變因)
#
# 架構(管線化:拍好的場景立刻進處理層,其餘場景繼續拍):
#   拍攝層 xargs -P CAP_JOBS(預設 6;實測併發 6 仍近線性,GPU 僅 566MiB,瓶頸在 CPU)
#   處理層 xargs -P PROC_JOBS(預設 3;GPU 密集,保守值)
#   評估   全部處理完後單次,兩組各一
# 完成標記:<場景目錄>/.nk_done(process_one.sh 寫);拍完標記 = scene_manifest.json 存在
#
# 用法: ./srp/nk_lowel/run_all.sh          # CAP_JOBS=6 PROC_JOBS=3 可覆寫
set -u
cd /home/cho/webots_program
CAP_JOBS="${CAP_JOBS:-6}"; PROC_JOBS="${PROC_JOBS:-3}"
SCENES=srp/nk_lowel/scenes_298.txt
N=$(wc -l < $SCENES)
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3

capture_set() {   # $1=el20|el30
  local SET=$1 VP
  [ "$SET" = el20 ] && VP=NONKINEMATIC_el20_az90_135_225_270.json \
                    || VP=NONKINEMATIC_el30_az90_135_225_270.json
  cat $SCENES | xargs -P "$CAP_JOBS" -I{} env \
    MULTICAM_SCENE={} MOVINGCAM_VIEWPOINTS=$VP \
    MULTICAM_ROOT=$PWD/data/captures_NONKINEMATIC_$SET \
    PATH=/home/cho/.pyenv/versions/webots_visual_hull/bin:$PATH \
    webots --minimize --batch --stdout worlds/ycb_movingcam_capture_nk.wbt \
    > /dev/null 2>&1
}

echo "===== 拍攝層啟動(背景,CAP_JOBS=$CAP_JOBS)$(date +%T) ====="
( capture_set el20; capture_set el30; touch /tmp/nk_capture_done ) &
CAPPID=$!

echo "===== 處理層啟動(PROC_JOBS=$PROC_JOBS)$(date +%T) ====="
rm -f /tmp/nk_capture_done
while true; do
  for SET in el20 el30; do
    R=$PWD/data/captures_NONKINEMATIC_$SET
    # 拍完(有 scene_manifest.json)且尚未處理(無 .nk_done)的場景
    READY=$(for s in $(cat $SCENES); do
              g=${s%%_scene*}
              [ -f "$R/multi_$g/$s/scene_manifest.json" ] && [ ! -f "$R/multi_$g/$s/.nk_done" ] && echo "$s"
            done)
    [ -n "$READY" ] && echo "$READY" | SET=$SET xargs -P "$PROC_JOBS" -I{} \
        env SET=$SET srp/nk_lowel/process_one.sh {} 2>/dev/null
  done
  done20=$(ls data/captures_NONKINEMATIC_el20/multi_*/*/.nk_done 2>/dev/null | wc -l)
  done30=$(ls data/captures_NONKINEMATIC_el30/multi_*/*/.nk_done 2>/dev/null | wc -l)
  echo "[$(date +%T)] 已處理 el20 $done20/$N  el30 $done30/$N"
  [ -f /tmp/nk_capture_done ] && [ "$done20" -ge "$N" ] && [ "$done30" -ge "$N" ] && break
  sleep 20
done
wait $CAPPID 2>/dev/null

echo "===== 評估 $(date +%T) ====="
for SET in el20 el30; do
  TAG=NK20; [ "$SET" = el30 ] && TAG=NK30
  echo "--- $SET"
  SELECT_N_VIEWS=13 SELECT_X_TAG=$TAG $PY srp/stage2_instances/match_eval_v2.py \
    --inst-root srp_hull_divB_t50_NK_$SET --hull-root NK_${SET}_hull 2>&1 | grep "^| all"
done
echo "===== 全部完成 $(date +%T) ====="
