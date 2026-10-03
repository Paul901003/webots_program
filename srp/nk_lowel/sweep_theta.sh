#!/bin/bash
# sweep_theta.sh — 對三組視角各掃 merge 的 θ,畫 (過切/物體, 沒分開率) 取捨曲線。
# 目的:分辨「NK 沒分開率較低」是真實改善,還是只是停在取捨曲線的另一端。
# 三組:base=A-3 12視角(有手臂)、el30/el20=NONKINEMATIC 13視角(無手臂)
# 母體:294 場共同場景(srp/nk_lowel/scenes_common294.txt)
# 輸出 root:srp_hull_divB_t{XX}_SW_{base,el20,el30}(全新後綴,不碰既有)
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
SCENES=$(cat srp/nk_lowel/scenes_common294.txt)
THETAS=0.2,0.3,0.4,0.5,0.6,0.7,0.8

run() {  # $1=標籤 $2=BASE_ROOT $3=HULL_ROOT_NAME $4=MV2_ROOT $5=SELECT_N_VIEWS $6=SELECT_X_TAG
  echo "===== merge $1  θ=$THETAS  $(date +%T) ====="
  env OUT_SUFFIX="_SW_$1" BASE_ROOT="$2" HULL_ROOT_NAME="$3" MV2_ROOT="$4" \
      ${5:+SELECT_N_VIEWS=$5} ${6:+SELECT_X_TAG=$6} THETAS=$THETAS \
      SAM_ROOT=$PWD/data/eval/$4 \
      $PY srp/stage2_instances/merge_div_guard.py $SCENES 2>&1 | grep -E "場景=|fail|done"
  for T in 20 30 40 50 60 70 80; do
    echo "--- 評估 $1 t$T"
    env ${5:+SELECT_N_VIEWS=$5} ${6:+SELECT_X_TAG=$6} MV2_ROOT="$4" \
      $PY srp/stage2_instances/match_eval_v2.py \
        --inst-root "srp_hull_divB_t${T}_SW_$1" --hull-root "$3" >/dev/null 2>&1 \
      || echo "   [FAIL] $1 t$T"
  done
}
run base srp_hull_semcluster_reNNfpSd_am1_stkb srp_hull_mv2_v12_am1 mobilesamv2_fast "" ""
run el30 NK_el30_semcluster NK_el30_hull NK_el30_mv2 13 NK30
run el20 NK_el20_semcluster NK_el20_hull NK_el20_mv2 13 NK20
echo "===== 全部完成 $(date +%T) ====="
