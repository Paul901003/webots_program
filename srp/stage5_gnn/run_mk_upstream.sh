#!/bin/bash
# run_mk_upstream.sh — SPEC_train_gnn_mk_20261126.md §1–§3 全量:MVS(float16)→ MVS 標記 → 語意分群(MVS 標記 + 保留小碎塊)
# ★ 新檔(2026-11-26,使用者確認規格、選 A=全部 float16)。只寫新 root,不覆蓋既有。
#   場景:srp/stage5_gnn/scenes_mk_4350.txt(4898 − 546 − nb6_scene0111/0056);新跑 MVS:scenes_mk_new_mvs.txt(4126 場,已跑過的 24 場自動略過)
#   輸出:data/eval/mvsanywhere/<場>/r640_dr/depth_*.npz(float16)
#         data/eval/srp_hull_mvsconfirm0_r640f16_am1/<場>/
#         data/eval/srp_hull_semclusterMKks_r640f16_am1_{stkb,occb,nb}/<場>/
#   每步結束斷言場數 = 4350;任何失敗 exit 1。已完成的場景自動略過(可重跑續做)。
#   2026-11-26 第一次跑在標記階段因系統記憶體不足被停(6 平行);改每程序 100 場、最多 3 個同時(單程序記憶體會累積)。
set -euo pipefail
cd /home/cho/webots_program
LOG=${LOG:-/home/cho/.claude/jobs/106f4592/tmp/mk_upstream}
mkdir -p "$LOG"
ALL=srp/stage5_gnn/scenes_mk_4350.txt
VH=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
E=$PWD/data/eval

echo "[$(date +%T)] §1 MVS" | tee -a "$LOG/main.log"
TODO=$(while read s; do [ $(ls data/eval/mvsanywhere/$s/r640_dr/depth_*.npz 2>/dev/null | wc -l) -eq 12 ] || echo $s; done < srp/stage5_gnn/scenes_mk_new_mvs.txt)
echo "  待跑 $(echo $TODO | wc -w) 場" | tee -a "$LOG/main.log"
if [ -n "$TODO" ]; then
  /home/cho/.venvs/mvsa/bin/python srp/stage4_probe/run_mvsanywhere.py $TODO --res r640 --depth-range hullbbox --no-ply --save-f16 > "$LOG/mvs.log" 2>&1
fi
n=$(while read s; do [ $(ls data/eval/mvsanywhere/$s/r640_dr/depth_*.npz 2>/dev/null | wc -l) -eq 12 ] && echo ok; done < $ALL | wc -l)
echo "  MVS 完整場數 $n / 4350" | tee -a "$LOG/main.log"; [ "$n" -eq 4350 ] || exit 1

echo "[$(date +%T)] §2 標記" | tee -a "$LOG/main.log"
TODO=$(while read s; do [ -f data/eval/srp_hull_mvsconfirm0_r640f16_am1/$s/instances.npz ] || echo $s; done < $ALL)
echo $TODO | tr ' ' '\n' | grep . > "$LOG/mark_todo.txt" || true
# 每個程序只做 100 場(單程序記憶體會隨場數累積:614 場後 10.6 GB 被 OOM),最多 3 個同時
[ -s "$LOG/mark_todo.txt" ] && xargs -a "$LOG/mark_todo.txt" -n 100 -P 3 env MVSA_DEPTH_FMT=npz MVSC_OUT=srp_hull_mvsconfirm0_r640f16_am1 \
    MVSC_NO_RESULT=1 OMP_NUM_THREADS=2 $VH srp/stage4_probe/mvs_confirm_hull.py --neigh 0 --mvsa r640_dr >> "$LOG/mark.log" 2>&1 || true
n=$(ls data/eval/srp_hull_mvsconfirm0_r640f16_am1 | grep -Fxf $ALL | wc -l)
echo "  標記場數 $n / 4350" | tee -a "$LOG/main.log"; [ "$n" -eq 4350 ] || exit 1

echo "[$(date +%T)] §3 分群" | tee -a "$LOG/main.log"
export HULL_ROOT=$E/srp_hull_mv2_v12_am1 SAM_ROOT=$E/mobilesamv2_fast CAPTURES_ROOT=$PWD/data/captures_fast \
       ARM_MASK_ROOT=$E/srp_arm_masks MVS_MARK_ROOT=srp_hull_mvsconfirm0_r640f16_am1
for g in stkb occb nb; do
  TODO=$(grep "^${g}[0-9]_" $ALL | while read s; do [ -f data/eval/srp_hull_semclusterMKks_r640f16_am1_$g/$s/instances.npz ] || echo $s; done)
  echo $TODO | tr ' ' '\n' | grep . > "$LOG/ks_todo_$g.txt" || true
done
for g in stkb occb nb; do   # 每程序 100 場、最多 3 個同時(依組依序)
  [ -s "$LOG/ks_todo_$g.txt" ] && xargs -a "$LOG/ks_todo_$g.txt" -n 100 -P 3 env OUT_ROOT=srp_hull_semclusterMKks_r640f16_am1_$g OMP_NUM_THREADS=2 \
      srp/stage2_instances/voxel_sem_cluster_reassign_soliddrop_mvsmark_keepsmall.py >> "$LOG/ks_$g.log" 2>&1 || true
done
n=0; for g in stkb occb nb; do n=$((n + $(ls data/eval/srp_hull_semclusterMKks_r640f16_am1_$g | grep -Fxf $ALL | wc -l))); done
echo "  分群場數 $n / 4350" | tee -a "$LOG/main.log"; [ "$n" -eq 4350 ] || exit 1
echo "[$(date +%T)] 完成" | tee -a "$LOG/main.log"
