#!/bin/bash
# 重訓第 2 步(2026-12-18 使用者同意):等 GT 長框完成 → 建圖 → 物體編號;每步檢查場數,失敗即停。
cd /home/cho/webots_program
L=data/eval/srp_formal_logs/graph_partition_gtb; GL=data/eval/srp_formal_logs/gtbboxgrow_bgonly
S=srp/stage5_gnn/scenes_mk_4350.txt
until grep -q "^EXIT" $GL/full.log; do sleep 30; done
grep -q "^EXIT 0" $GL/full.log || { echo "FAIL gt exit $(date -Is)" >> $L/status.txt; exit 1; }
n=$(ls data/eval/srp_hull_gtbboxgrow_bgonly_am1 | grep -c scene); [ "$n" = 4350 ] || { echo "FAIL gt count $n $(date -Is)" >> $L/status.txt; exit 1; }
echo "GT_OK 4350 $(date -Is)" >> $L/status.txt
OUT_DIR=gnn_graph_partition_gtb GT_ROOT=srp_hull_gtbboxgrow_bgonly_am1 OMP_NUM_THREADS=2 xargs -n 50 -P 4 sh -c '/usr/bin/time -f "BATCH maxrss_kb %M wall %e" srp/stage5_gnn/build_graph_partition.py "$@"' _ < $S > $L/graph.log 2>&1 || { echo "FAIL graph $(date -Is)" >> $L/status.txt; exit 1; }
n=$(ls data/eval/gnn_graph_partition_gtb | grep -c npz); [ "$n" = 4350 ] || { echo "FAIL graph count $n $(date -Is)" >> $L/status.txt; exit 1; }
echo "GRAPH_OK 4350 $(date -Is)" >> $L/status.txt
xargs -n 200 -P 4 srp/stage5_gnn/build_node_obj_partition.py gnn_graph_partition_gtb srp_hull_semclsPart_bgonly_am1 < $S > $L/nodeobj.log 2>&1 || { echo "FAIL nodeobj $(date -Is)" >> $L/status.txt; exit 1; }
n=$(ls data/eval/gnn_graph_partition_gtb_nodeobj | grep -c npz); [ "$n" = 4350 ] || { echo "FAIL nodeobj count $n $(date -Is)" >> $L/status.txt; exit 1; }
echo "ALL_DONE $(date -Is)" >> $L/status.txt
