#!/bin/bash
# 重訓第 3 步 + 後處理評估(2026-12-18 使用者同意規格)。每步檢查,失敗寫 status 停止。
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
L=data/eval/srp_formal_logs/partgtb; GS=data/eval/srp_formal_logs/graph_partition_gtb/status.txt
S=$(realpath srp/stage5_gnn/scenes_mk_4350.txt); T=partgtb_occmalisBCEmpdp005_pbn_lr1e4; D=partgtb
MG=srp_hull_divB_t101_${D}p9; BB=srp_hull_predbboxgrow_${D}p9
st() { echo "$1 $(date -Is)" >> $L/status.txt; }
die() { st "FAIL $1"; exit 1; }
chk() { local n e; n=$(grep -c '"scene"' "$1" || true); e=$(grep -c 'Error\|Traceback' "$1" || true); [ "$n" = "$2" ] && [ "$e" = 0 ] || die "$(basename $1) $n/$2 err$e"; }
until grep -q "ALL_DONE\|FAIL" $GS 2>/dev/null; do sleep 30; done
grep -q ALL_DONE $GS || die "graph step"
st START_CV
GNN_GRAPH_DIR=gnn_graph_partition_gtb MALIS_LAMBDA=1 MALIS_W_BCE=1 GNN_DROPOUT=0 GNN_WD=0.01 GNN_DROPOUT_MP=0.05 \
  $PY srp/stage5_gnn/train_v3_malis.py --tag $T --lr 1e-4 --precise-bn --model v4 --layers 5 --seed 0 --scenes $S > $L/train.log 2>&1 || die train_cv
st CV_DONE
GNN_GRAPH_DIR=gnn_graph_partition_gtb MALIS_LAMBDA=1 MALIS_W_BCE=1 GNN_DROPOUT=0 GNN_WD=0.01 GNN_DROPOUT_MP=0.05 \
  $PY srp/stage5_gnn/train_v3_malis.py --mode full --tag $T --lr 1e-4 --precise-bn --model v4 --layers 5 --seed 0 --scenes $S > $L/train_full.log 2>&1 || die train_full
st FULL_DONE
$PY srp/stage5_gnn/split_pair_score.py $T $D > $L/split.log 2>&1 || die split
pids=()
for g in nb occb stkb; do grep "^${g}[0-9]_" $S > $L/sc_$g.txt
  BASE_ROOT=srp_hull_semclsPart_bgonly_am1_$g HULL_ROOT_NAME=srp_hull_mv2bgonly_v12_am1 CAPTURES_ROOT=$PWD/data/captures_fast GRAPH_DIR=gnn_graph_partition_gtb \
  PROB_THR=0.9 THETAS=1.01 PAIR_SCORE=pair_score_${D}_$g.csv OUT_SUFFIX=_${D}p9_$g OMP_NUM_THREADS=2 \
  $PY srp/stage2_instances/merge_gbm_guard_partition.py $(cat $L/sc_$g.txt) > $L/merge_$g.log 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait $p || die merge; done
for g in nb occb stkb; do n=$(ls data/eval/${MG}_$g | grep -c scene); [ "$n" = $(wc -l < $L/sc_$g.txt) ] || die "merge count $g $n"; done
st MERGE_DONE
IN_ROOT=$MG OUT_ROOT=$BB OMP_NUM_THREADS=2 xargs -n 50 -P 6 $PY srp/stage5_gnn/pred_bbox_grow_partition.py < $S > $L/bbox.log 2>&1 || die bbox
chk $L/bbox.log 4350; st BBOX_DONE
xargs -n 500 -P 1 $PY srp/stage5_gnn/drop_small_regrow.py $MG $BB 50 < $S > $L/drop.log 2>&1 || die drop
chk $L/drop.log 4350; st DROP_DONE
IN_ROOT=${MG}_drop50 OUT_ROOT=${BB}_drop50 OMP_NUM_THREADS=2 xargs -n 50 -P 6 $PY srp/stage5_gnn/pred_bbox_grow_partition.py < $S > $L/regrow.log 2>&1 || die regrow
chk $L/regrow.log 4350; st REGROW_DONE
for x in "B_merge_$D $MG" "C_bbox_$D $BB" "C2_bbox_drop50_$D ${BB}_drop50"; do set -- $x
  OWNER_ROOT=srp_hull_meshowner_bgonly_am1 OUT_ROOT=srp_stage_records_partition srp/stage5_gnn/eval_mk/stage_records_owner.py $1 $2 $S >> $L/eval.log 2>&1 || die "eval $1"; done
st ALL_DONE
