#!/bin/bash
# rerun_nk_fixed.sh — 修掉 eval_merge_rules.py:37 寫死 captures_fast 後,重建 NK 兩組的 div 合併並重評。
# 原因:舊 _SW_el30/_SW_el20 的 span 訊號與候選邊集只用到 3~4/13 視角(其餘位姿找不到被靜默跳過),
#       且 el90 讀到手臂版位姿(roll/yaw 差 6.2°/9.6°) → 與 base(12/12)基準不一致,不可比。
# 本腳本【覆寫】srp_hull_div{A,B}_t{20..80}_SW_{el30,el20}(使用者 2026-10-02 指示覆寫壞資料)。
# base 不重跑:位姿本來就齊,已驗證修改對 base 是 no-op(divA/divB × 7θ × 5場,70 組 labels 全同)。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
SCENES=$(cat srp/nk_lowel/scenes_common294.txt)
THETAS=0.2,0.3,0.4,0.5,0.6,0.7,0.8
LOG=srp/nk_lowel/logs_rerun; mkdir -p $LOG

for SET in el30 el20; do
  case $SET in el20) TAG=NK20 ;; el30) TAG=NK30 ;; esac
  echo "===== merge $SET  θ=$THETAS  $(date +%T) ====="
  env OUT_SUFFIX="_SW_$SET" BASE_ROOT="NK_${SET}_semcluster" HULL_ROOT_NAME="NK_${SET}_hull" \
      MV2_ROOT="NK_${SET}_mv2" SELECT_N_VIEWS=13 SELECT_X_TAG=$TAG THETAS=$THETAS \
      SAM_ROOT=$PWD/data/eval/NK_${SET}_mv2 \
      CAPTURES_ROOT=$PWD/data/captures_NONKINEMATIC_$SET \
      $PY srp/stage2_instances/merge_div_guard.py $SCENES >"$LOG/merge_$SET.log" 2>&1
  echo "  [fail] 行數: $(grep -c '^\[fail\]' "$LOG/merge_$SET.log")"
  grep '^\[fail\]' "$LOG/merge_$SET.log" | head -5
  for T in 20 30 40 50 60 70 80; do
    env SELECT_N_VIEWS=13 SELECT_X_TAG=$TAG MV2_ROOT="NK_${SET}_mv2" \
      $PY srp/stage2_instances/match_eval_v2.py \
        --inst-root "srp_hull_divB_t${T}_SW_$SET" --hull-root "NK_${SET}_hull" \
        >"$LOG/eval_${SET}_t$T.log" 2>&1 \
      && echo "  [ok] $SET t$T  $(grep '^| all |' "$LOG/eval_${SET}_t$T.log")" \
      || echo "  [FAIL] $SET t$T"
  done
done
echo "===== 全部完成 $(date +%T) ====="
