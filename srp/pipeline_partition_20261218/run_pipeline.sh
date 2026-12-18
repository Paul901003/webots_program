#!/bin/bash
# run_pipeline.sh — 新管線(空場景去背 + 不重疊遮罩 + 重訓 GNN)完整流程,2026-12-17~18 實際跑過的指令整理成一支。
# ★ 每一步的指令、參數、root 與當時全量執行時相同(當時分散在多個 nohup / 排程腳本執行,日誌位置見各步註解);
#   本檔把它們串成可重跑的順序。所有輸出 root 已存在時各腳本會 raise(不覆蓋)。
# 結果與數字:srp/RESULT_partition_pipeline_gnn_20261218.md;設計決策:srp/AUDIT_pipeline_intent_vs_code_20261217.md。
# 用法:srp/pipeline_partition_20261218/run_pipeline.sh [步驟...]   (預設全部:capture hull mvs shell part group owner gt graph train post eval)
set -e
cd "$(dirname "$0")/../.."
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
export CUDACXX=/usr/local/cuda-12.6/bin/nvcc
S=srp/stage5_gnn/scenes_mk_4350.txt                       # 4350 場(nb 1384 / occb 1636 / stkb 1330)
L=data/eval/srp_formal_logs/pipeline_partition; mkdir -p $L
STEPS=${*:-capture hull mvs shell part group owner gt graph train post eval}
has() { [[ " $STEPS " == *" $1 "* ]]; }
T=partgtb_occmalisBCEmpdp005_pbn_lr1e4; D=partgtb
MG=srp_hull_divB_t101_${D}p9; BB=srp_hull_predbboxgrow_${D}p9
chk() { local n e; n=$(grep -c '"scene"' "$1" || true); e=$(grep -c 'Error\|Traceback' "$1" || true)
        [ "$n" = "$2" ] && [ "$e" = 0 ] || { echo "✗ $(basename $1): $n/$2 場,錯誤 $e"; exit 1; }; }

# 0. 拍空場景(背景相減用;需 data/scene_plans/empty_scene_plan.json,本目錄有一份副本)
if has capture; then
  [ -f data/scene_plans/empty_scene_plan.json ] || cp srp/pipeline_partition_20261218/empty_scene_plan.json data/scene_plans/
  MULTICAM_VIEWPOINTS=selected_viewpoints_multi_n12_x+035.json MULTICAM_SCENE=empty_scene0001 \
  MULTICAM_ROOT=$PWD/data/captures_fast SKIP_DEPTH=1 webots --batch --minimize --stdout --stderr worlds/ycb_multicam_capture_empty.wbt
fi
# 1. hull:前景 = SAM 遮罩聯集 ∩ 與空場景不同的像素(原日誌 data/eval/srp_hull_mv2bgonly_v12_am1/_logs/full_20261217.log)
if has hull; then
  SAM_ROOT=$PWD/data/eval/mobilesamv2_fast CAPTURES_ROOT=$PWD/data/captures_fast \
    srp/stage1_hull/run_scene_bgonly.py $(cat $S) --num-views 12 --allow-miss 1 --root srp_hull_mv2bgonly_v12_am1 > $L/hull.log 2>&1
fi
# 2. MVS 深度(工作空間框;原日誌 data/eval/mvsanywhere/_logs/wsbox_full_20261217.log)
if has mvs; then srp/stage4_probe/run_mvsanywhere_v2.py $(cat $S) --depth-range wsbox --out-name r640_wsbox > $L/mvs.log 2>&1; fi
# 3. MVS 修正殼(原日誌 data/eval/srp_hull_mvssurf_bgonlyB_am1/_logs/full_20261217.log)
if has shell; then
  srp/stage4_probe/mvs_surface_hull_v2.py $(cat $S) --hull-root srp_hull_mv2bgonly_v12_am1 --mvs r640_wsbox --out-root srp_hull_mvssurf_bgonlyB_am1 > $L/shell.log 2>&1
fi
# 4. 不重疊遮罩 + 每區 CLIP(GPU 版;與 CPU 版 partition_masks_bg.py 已驗證 58 場逐位相同)
#    (原日誌 data/eval/mv2bg_partition/_logs/full_20261218/part.log)
if has part; then srp/stage2_instances/partition_masks_bg_gpu.py $(cat $S) > $L/part.log 2>&1; fi
# 5. 分群建實例 → srp_hull_semclsPart_bgonly_am1_{nb,occb,stkb}
if has group; then xargs -n 200 -P 4 srp/stage2_instances/voxel_sem_cluster_partition.py < $S > $L/group.log 2>&1; fi
# 6. 評估用純度欄位(GT mesh owner);★ 連續跑會累積記憶體(曾 OOM 被砍),每 50 場重開、最多 2 支
if has owner; then xargs -n 50 -P 2 srp/stage4_probe/build_mesh_owner_bgonly.py < $S > $L/owner.log 2>&1; fi
# 7. 新 hull 上的 GT 長框(訓練標籤;原日誌 data/eval/srp_formal_logs/gtbboxgrow_bgonly/full.log)
if has gt; then xargs -n 50 -P 4 srp/stage4_probe/gt_bbox_grow_labels_bgonly.py < $S > $L/gt.log 2>&1; fi
# 8. 建圖 + 群物體編號(原日誌 data/eval/srp_formal_logs/graph_partition_gtb/)
if has graph; then
  OUT_DIR=gnn_graph_partition_gtb GT_ROOT=srp_hull_gtbboxgrow_bgonly_am1 OMP_NUM_THREADS=2 \
    xargs -n 50 -P 4 srp/stage5_gnn/build_graph_partition.py < $S > $L/graph.log 2>&1
  xargs -n 200 -P 4 srp/stage5_gnn/build_node_obj_partition.py gnn_graph_partition_gtb srp_hull_semclsPart_bgonly_am1 < $S > $L/nodeobj.log 2>&1
fi
# 9. 訓練(正式設定 occmalisBCEmpdp005):5-fold 交叉驗證 + 最終權重(原日誌 data/eval/srp_formal_logs/partgtb/)
if has train; then
  for MODE in cv full; do
    GNN_GRAPH_DIR=gnn_graph_partition_gtb MALIS_LAMBDA=1 MALIS_W_BCE=1 GNN_DROPOUT=0 GNN_WD=0.01 GNN_DROPOUT_MP=0.05 \
      $PY srp/stage5_gnn/train_v3_malis.py --mode $MODE --tag $T --lr 1e-4 --precise-bn --model v4 --layers 5 --seed 0 --scenes $(realpath $S) > $L/train_$MODE.log 2>&1
  done
fi
# 10. 後處理:交叉驗證分數 → 合併(P>0.9、θ=1.01;single linkage)→ 長框 → 清 <50 voxel → 重長框
if has post; then
  $PY srp/stage5_gnn/split_pair_score.py $T $D
  for g in nb occb stkb; do grep "^${g}[0-9]_" $S > $L/sc_$g.txt
    BASE_ROOT=srp_hull_semclsPart_bgonly_am1_$g HULL_ROOT_NAME=srp_hull_mv2bgonly_v12_am1 CAPTURES_ROOT=$PWD/data/captures_fast GRAPH_DIR=gnn_graph_partition_gtb \
    PROB_THR=0.9 THETAS=1.01 PAIR_SCORE=pair_score_${D}_$g.csv OUT_SUFFIX=_${D}p9_$g OMP_NUM_THREADS=2 \
      $PY srp/stage2_instances/merge_gbm_guard_partition.py $(cat $L/sc_$g.txt) > $L/merge_$g.log 2>&1
  done
  IN_ROOT=$MG OUT_ROOT=$BB OMP_NUM_THREADS=2 xargs -n 50 -P 6 $PY srp/stage5_gnn/pred_bbox_grow_partition.py < $S > $L/bbox.log 2>&1; chk $L/bbox.log 4350
  xargs -n 500 -P 1 $PY srp/stage5_gnn/drop_small_regrow.py $MG $BB 50 < $S > $L/drop.log 2>&1; chk $L/drop.log 4350
  IN_ROOT=${MG}_drop50 OUT_ROOT=${BB}_drop50 OMP_NUM_THREADS=2 xargs -n 50 -P 6 $PY srp/stage5_gnn/pred_bbox_grow_partition.py < $S > $L/regrow.log 2>&1; chk $L/regrow.log 4350
fi
# 11. 評估(洩漏;純度欄位 = meshowner_bgonly)
if has eval; then
  for x in "A_partition_full srp_hull_semclsPart_bgonly_am1" "B_merge_$D $MG" "C_bbox_$D $BB" "C2_bbox_drop50_$D ${BB}_drop50"; do set -- $x
    OWNER_ROOT=srp_hull_meshowner_bgonly_am1 OUT_ROOT=srp_stage_records_partition srp/stage5_gnn/eval_mk/stage_records_owner.py $1 $2 $S >> $L/eval.log 2>&1
  done
fi
echo "done: $STEPS"
