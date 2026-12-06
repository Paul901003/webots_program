#!/bin/bash
# run_formal_pipeline.sh — 正式模型(BCE+MALIS λ=1 + 訊息傳遞層 dropout 0.05,v4 5 層,occupancy 圖)從訓練到最終實例的完整流程。
#
# ★ 新檔(2026-12-04):由暫存區的 run9.sh(訓練+拆分+合併+記錄)與 run10.sh(長框+drop50+重長框+記錄)搬入,參數原樣;
#   場景清單改為從 SCENES 依組別前綴取(原暫存區 sc_{g}.txt 已核對與 scenes_mk_4350.txt 依前綴取出完全相同)。
#   正式模型 = TAG occmalisBCEmpdp005、seed 0(使用者 11-30 決定;見 SPEC_mvssurf_pipeline_20261128.md §6.1)。
#
# 用法:srp/stage5_gnn/run_formal_pipeline.sh <TAG> [步驟...]
#   步驟(預設全部,依序):train full split merge recB bbox recC drop regrow recC2
#     full(2026-12-06 加)= 最終權重:全部場景抽 10% 驗證、同早停,輸出 ckpt_<TAG>_pbn_lr1e4_full_{es,best}.pt(部署/新場景用;評估用交叉驗證)
#   env:SCENES   場景清單檔(預設 srp/stage5_gnn/scenes_mk_4350.txt)
#        SCORE_TAG 拆分時讀哪個訓練結果的分數(預設 = TAG;驗證用:不重訓、讀既有分數寫到新 TAG)
#        SEED(預設 0)、JOBS 平行數(預設 6)、LOG 日誌目錄(預設 data/eval/srp_formal_logs/<TAG>)
# 輸入:data/eval/gnn_graph_mvssurf_occ(建圖)、srp_hull_semclusterMVSSe2_r640f16_am1_{g}(分群 A)、srp_hull_mv2_v12_am1(hull)、data/captures_fast
# 輸出:srp/stage5_gnn/{ckpt,loss_curve,train_meta}_<TAG>_pbn_lr1e4*、srp/stage2_instances/pair_score_<TAG>_pbn_lr1e4_{g}.csv、
#       data/eval/srp_hull_divB_t101_<TAG>p9_{g}(合併)、srp_hull_predbboxgrow_<TAG>p9_{g}(第一次長框)、
#       srp_hull_divB_t101_<TAG>p9_drop50_{g}、srp_hull_predbboxgrow_<TAG>p9_drop50_{g}(最終實例)、
#       data/eval/srp_stage_records_mvssurf/{B_merge,C_bbox,C2_bbox_drop50}_<TAG>*.csv
# 任一輸出已存在就停(merge_gbm_guard.py 本身不擋覆蓋,這裡先擋)。
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
TAG=$1; shift; STEPS=${*:-train full split merge recB bbox recC drop regrow recC2}
SCENES=$(realpath "${SCENES:-srp/stage5_gnn/scenes_mk_4350.txt}"); SCORE_TAG=${SCORE_TAG:-$TAG}; SEED=${SEED:-0}; JOBS=${JOBS:-6}
LOG=${LOG:-data/eval/srp_formal_logs/$TAG}; mkdir -p "$LOG"
T=${TAG}_pbn_lr1e4; MG=srp_hull_divB_t101_${TAG}p9; BB=srp_hull_predbboxgrow_${TAG}p9
has() { [[ " $STEPS " == *" $1 "* ]]; }
sc_of() { grep "^$1[0-9]_" "$SCENES" || true; }
noexist() { for g in stkb occb nb; do [ ! -e "data/eval/$1_$g" ] || { echo "已存在 data/eval/$1_$g,停止"; exit 1; }; done; }
chk() { # $1=日誌 $2=應有場數:每場一行 "scene" 且無 Error/Traceback
  local n; n=$(grep -c '"scene"' "$1" || true); local e; e=$(grep -c 'Error\|Traceback' "$1" || true)
  echo "  $(basename "$1"): $n/$2 場,錯誤 $e"; [ "$n" = "$2" ] && [ "$e" = 0 ] || { echo "  ✗ 停止"; exit 1; }; }
N=$(wc -l < "$SCENES"); echo "[$(date +%T)] TAG=$TAG 場景 $N($SCENES) 步驟:$STEPS"

if has train; then
  GNN_GRAPH_DIR=gnn_graph_mvssurf_occ MALIS_LAMBDA=1 MALIS_W_BCE=1 GNN_DROPOUT=0 GNN_WD=0.01 GNN_DROPOUT_MP=0.05 \
    $PY srp/stage5_gnn/train_v3_malis.py --tag "$T" --lr 1e-4 --precise-bn --model v4 --layers 5 --seed "$SEED" --scenes "$SCENES" > "$LOG/train.log" 2>&1
  grep -v Warn "$LOG/train.log" | tail -7
fi
if has full; then
  GNN_GRAPH_DIR=gnn_graph_mvssurf_occ MALIS_LAMBDA=1 MALIS_W_BCE=1 GNN_DROPOUT=0 GNN_WD=0.01 GNN_DROPOUT_MP=0.05 \
    $PY srp/stage5_gnn/train_v3_malis.py --mode full --tag "$T" --lr 1e-4 --precise-bn --model v4 --layers 5 --seed "$SEED" --scenes "$SCENES" > "$LOG/train_full.log" 2>&1
  grep -v Warn "$LOG/train_full.log" | tail -3
fi
if has split; then $PY srp/stage5_gnn/split_pair_score.py "${SCORE_TAG}_pbn_lr1e4" "$T"; fi
if has merge; then
  noexist "$MG"
  for g in stkb occb nb; do
    S=$(sc_of $g); [ -n "$S" ] || continue
    BASE_ROOT=srp_hull_semclusterMVSSe2_r640f16_am1_$g HULL_ROOT_NAME=srp_hull_mv2_v12_am1 CAPTURES_ROOT=$REPO/data/captures_fast PROB_THR=0.9 THETAS=1.01 \
      PAIR_SCORE=pair_score_${T}_$g.csv OUT_SUFFIX=_${TAG}p9_$g OMP_NUM_THREADS=2 $PY srp/stage2_instances/merge_gbm_guard.py $S > "$LOG/merge_$g.log" 2>&1 &
  done; wait
  for g in stkb occb nb; do echo "  merged $g $(ls data/eval/${MG}_$g 2>/dev/null | wc -l)/$(sc_of $g | wc -l)"; done
fi
if has recB; then $PY srp/stage5_gnn/eval_mk/stage_records.py B_merge_$TAG "$MG" "$SCENES" > "$LOG/recB.log" 2>&1; tail -1 "$LOG/recB.log"; fi
if has bbox; then
  noexist "$BB"; IN_ROOT=$MG OUT_ROOT=$BB OMP_NUM_THREADS=2 xargs -n 1 -P "$JOBS" $PY srp/stage5_gnn/pred_bbox_grow.py < "$SCENES" > "$LOG/bbox.log" 2>&1; chk "$LOG/bbox.log" "$N"; fi
if has recC; then $PY srp/stage5_gnn/eval_mk/stage_records.py C_bbox_$TAG "$BB" "$SCENES" > "$LOG/recC.log" 2>&1; tail -1 "$LOG/recC.log"; fi
if has drop; then
  noexist "${MG}_drop50"; xargs -n 200 -P "$JOBS" $PY srp/stage5_gnn/drop_small_regrow.py "$MG" "$BB" 50 < "$SCENES" > "$LOG/drop.log" 2>&1; chk "$LOG/drop.log" "$N"; fi
if has regrow; then
  noexist "${BB}_drop50"; IN_ROOT=${MG}_drop50 OUT_ROOT=${BB}_drop50 OMP_NUM_THREADS=2 xargs -n 1 -P "$JOBS" $PY srp/stage5_gnn/pred_bbox_grow.py < "$SCENES" > "$LOG/regrow.log" 2>&1; chk "$LOG/regrow.log" "$N"; fi
if has recC2; then $PY srp/stage5_gnn/eval_mk/stage_records.py C2_bbox_drop50_$TAG "${BB}_drop50" "$SCENES" > "$LOG/recC2.log" 2>&1; tail -1 "$LOG/recC2.log"; fi
echo "[$(date +%T)] done"
