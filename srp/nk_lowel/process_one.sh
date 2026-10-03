#!/bin/bash
# process_one.sh — 對單一場景跑 NONKINEMATIC 低仰角實驗的步驟 2~6(拍攝之後、評估之前)。
# ★ 新檔。既有 run_capture_dataset.sh 是逐場序列、只管拍攝,結構不同,故另開。
# 用法: SET=el20|el30 ./process_one.sh <scene>
# 完成後寫 <場景目錄>/.nk_done 當標記(poller 用它判斷已處理)。
set -eu
cd /home/cho/webots_program
SC="$1"; SET="${SET:?需要 SET=el20 或 el30}"
case "$SET" in
  el20) TAG=NK20 ;;
  el30) TAG=NK30 ;;
  *) echo "[錯誤] SET 只能是 el20 或 el30"; exit 1 ;;
esac
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
GS=/home/cho/.pyenv/versions/grounded_sam/bin/python3
CAP=$PWD/data/captures_NONKINEMATIC_$SET
G=$(echo "$SC" | sed 's/_scene.*//')
SDIR=$CAP/multi_$G/$SC
export SELECT_N_VIEWS=13 SELECT_X_TAG=$TAG
export MV2_ROOT=NK_${SET}_mv2        # ★ merge 鏈的遮罩根目錄(不設會讀到舊 mobilesamv2_fast)
LOG=$PWD/srp/nk_lowel/logs_$SET; mkdir -p "$LOG"

[ -f "$SDIR/.nk_done" ] && exit 0

# [2] class-agnostic 遮罩
CAPTURES_ROOT=$CAP SAM_OUT_ROOT=$PWD/data/eval/NK_${SET}_mv2 \
  $GS mobilesamv2/mobilesamv2_seg.py "$SC" >"$LOG/$SC.log" 2>&1
# [3] visual hull(13 視角,allow_miss=1 與既有 12 視角設定一致)
SAM_ROOT=$PWD/data/eval/NK_${SET}_mv2 CAPTURES_ROOT=$CAP \
  ARM_MASK_ROOT=$PWD/data/eval/__no_arm__ \
  $PY srp/stage1_hull/run_scene.py "$SC" --num-views 13 --allow-miss 1 \
      --root NK_${SET}_hull >"$LOG/$SC.log" 2>&1
# [3b] 表面遮罩
HULL_ROOT=$PWD/data/eval/NK_${SET}_hull \
  $PY srp/stage2_instances/add_surface_mask.py "$SC" --root NK_${SET}_hull >"$LOG/$SC.log" 2>&1
# [4] 語意分群(DROP_ARM=0:本 world 無手臂,無剪影可用)
VOTE=footprint DROP_ARM=0 \
  SAM_ROOT=$PWD/data/eval/NK_${SET}_mv2 HULL_ROOT=$PWD/data/eval/NK_${SET}_hull \
  CAPTURES_ROOT=$CAP OUT_ROOT=NK_${SET}_semcluster \
  $PY srp/stage2_instances/voxel_sem_cluster_reassign_soliddrop.py "$SC" \
      --n-views 13 --sem-thr 0.4 >"$LOG/$SC.log" 2>&1
# [5] div 合併
OUT_SUFFIX=_NK_$SET BASE_ROOT=NK_${SET}_semcluster HULL_ROOT_NAME=NK_${SET}_hull THETAS=0.5 \
  SAM_ROOT=$PWD/data/eval/NK_${SET}_mv2 CAPTURES_ROOT=$CAP \
  $PY srp/stage2_instances/merge_div_guard.py "$SC" >"$LOG/$SC.log" 2>&1
# [6] v2 可見性索引
HULL_ROOT=$PWD/data/eval/NK_${SET}_hull CAPTURES_ROOT=$CAP \
  $PY srp/stage2_instances/build_vis_index_v2.py "$SC" >"$LOG/$SC.log" 2>&1

# ★ fail-loud:merge 會自己 try/except 吞例外,必須檢查產物真的存在才算完成
for R in NK_${SET}_mv2 NK_${SET}_hull NK_${SET}_semcluster srp_hull_divB_t50_NK_$SET; do
  [ -d "$PWD/data/eval/$R/$SC" ] || { echo "[FAIL] $SET $SC: 缺 $R/$SC(見 $LOG/$SC.log)"; exit 1; }
done
[ -f "$PWD/data/eval/NK_${SET}_hull/$SC/vis_index_12v_v2.npz" ] || {
  echo "[FAIL] $SET $SC: 缺 vis_index"; exit 1; }
touch "$SDIR/.nk_done"
echo "[done] $SET $SC"
