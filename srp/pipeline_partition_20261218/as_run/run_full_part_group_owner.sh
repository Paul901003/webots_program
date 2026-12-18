#!/bin/bash
# 全量(2026-12-18,使用者同意):① GPU 切新遮罩+CLIP 依序 → ② 分群 4 份 + 真值 4 份平行 → ③ 評估(nb/occb/stkb)。任一步失敗即停。
cd /home/cho/webots_program
T=data/eval/mv2bg_partition/_logs/full_20261218
echo "START $(date -Is)" > $T/status.txt
srp/stage2_instances/partition_masks_bg_gpu.py $(cat $T/todo.txt) > $T/part.log 2>&1 || { echo "FAIL part $(date -Is)" >> $T/status.txt; exit 1; }
echo "PART_DONE $(date -Is)" >> $T/status.txt
for i in 0 1 2 3; do awk -v i=$i 'NR%4==i' $T/todo.txt > $T/shard$i.txt; done
pids=()
for i in 0 1 2 3; do
  srp/stage2_instances/voxel_sem_cluster_partition.py $(cat $T/shard$i.txt) > $T/group$i.log 2>&1 & pids+=($!)
  srp/stage4_probe/build_mesh_owner_bgonly.py $(cat $T/shard$i.txt) > $T/owner$i.log 2>&1 & pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail = 0 ] || { echo "FAIL group/owner $(date -Is)" >> $T/status.txt; exit 1; }
echo "GROUP_OWNER_DONE $(date -Is)" >> $T/status.txt
for g in nb occb stkb; do grep "^$g" srp/stage5_gnn/scenes_mk_4350.txt > $T/eval_$g.txt; done
cat $T/eval_nb.txt $T/eval_occb.txt $T/eval_stkb.txt > $T/eval_all.txt
OWNER_ROOT=srp_hull_meshowner_bgonly_am1 OUT_ROOT=srp_stage_records_partition srp/stage5_gnn/eval_mk/stage_records_owner.py A_partition_full srp_hull_semclsPart_bgonly_am1 $T/eval_all.txt > $T/eval.log 2>&1 || { echo "FAIL eval $(date -Is)" >> $T/status.txt; exit 1; }
echo "ALL_DONE $(date -Is)" >> $T/status.txt
