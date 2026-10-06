#!/bin/bash
# run_nb_occb.sh — 把 nb(1696 場)與 occb(1640 場)補跑完整管線並評估。
# ★ 新檔。occb 先跑完整條再跑 nb(occb 的結果可早約 4 小時看到)。
#
# 為什麼要跑:這兩組只做到 hull 就停了,缺 surface / 手臂剪影 / donut CLIP 特徵 /
#   語意分群 / 評估索引。而且它們是【無 on 關係】的場景類型(nb 平放、occb 遮擋),
#   GBM 只用 stkb(全堆疊)訓練過 → 套到這兩組是【跨場景類型的泛化測試】。
#
# ⚠ 報表必須標註:
#   - nb/occb 的 on 關係 = 0(已全掃驗證)→ 沒分開率【無定義】,
#     錯誤合併改看「沒找到數 / 找到率」(兩群被誤併 → 一方失去所有群 → 沒找到)
#   - GEX 三組都是 0 → 無任何排除
#   - GBM 是 stkb 訓練的,非同分布
#   - 三組絕對數字不可互比(物體數、場景性質都不同)
#
# 參數一律沿用 stkb(從 build_meta 抄):voxel 0.005 / allow_miss=1 / 12 視角 A-3 /
#   VOTE=footprint / occluder=solid / reassign=connected_or_drop / donut=true /
#   nest_thr=0.8 / sem_thr=0.4 / min_vox=50 / DROP_ARM=1 / ARM_DROP_THR=0.5
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
PY310=/home/cho/.pyenv/versions/3.10.10/bin/python3
LOG=srp/nk_lowel/logs_nbocc

need() {  # need <實際> <預期> <說明>
  if [ "$1" != "$2" ]; then echo "  ✗ 失敗:$3 = $1,預期 $2 → 中止"; exit 1; fi
  echo "  ✓ $3 = $1 / $2"
}

for G in occb nb; do
  SCF=srp/nk_lowel/scenes_$G.txt
  N=$(wc -l < $SCF)
  SCENES=$(cat $SCF)
  SEM=srp_hull_semcluster_reNNfpSd_am1_$G
  echo ""
  echo "############################################################"
  echo "# $G($N 場)  開始 $(date '+%F %T')"
  echo "############################################################"

  echo "===== [1/7] hull 加 surface(壓縮+原子寫入)$(date +%T) ====="
  $PY srp/stage2_instances/add_surface_mask_v2.py $G\3 $G\4 $G\5 $G\6 \
      --root srp_hull_mv2_v12_am1 --skip-existing >"$LOG/${G}_1_surface.log" 2>&1
  echo "  exit=$?"; tail -3 "$LOG/${G}_1_surface.log" | sed 's/^/    /'
  c=0; for n in 3 4 5 6; do c=$((c+$($PY -c "
import numpy as np,glob
print(sum(1 for p in glob.glob('data/eval/srp_hull_mv2_v12_am1/$G${n}_scene*/hull.npz') if 'surface' in np.load(p).files))
"))); done
  need "$c" "$N" "含 surface 的 hull"

  echo "===== [2/7] 手臂剪影 $(date +%T) ====="
  $PY310 srp/stage1_hull/arm_silhouette.py $G\3 $G\4 $G\5 $G\6 >"$LOG/${G}_2_arm.log" 2>&1
  echo "  exit=$?"; tail -2 "$LOG/${G}_2_arm.log" | sed 's/^/    /'
  need "$(ls -d data/eval/srp_arm_masks/${G}[3456]_scene*/ 2>/dev/null | wc -l)" "$N" "手臂剪影場數"

  echo "===== [3/7] 語意分群(首次會算並存 donut CLIP 特徵)$(date +%T) ====="
  env VOTE=footprint DROP_ARM=1 \
      SAM_ROOT=$PWD/data/eval/mobilesamv2_fast HULL_ROOT=$PWD/data/eval/srp_hull_mv2_v12_am1 \
      CAPTURES_ROOT=$PWD/data/captures_fast ARM_MASK_ROOT=$PWD/data/eval/srp_arm_masks \
      OUT_ROOT=$SEM \
    $PY srp/stage2_instances/voxel_sem_cluster_reassign_soliddrop.py $SCENES \
        --n-views 12 --sem-thr 0.4 >"$LOG/${G}_3_semcluster.log" 2>&1
  echo "  exit=$?  Traceback 數: $(grep -c Traceback "$LOG/${G}_3_semcluster.log")"
  need "$(ls -d data/eval/$SEM/*_scene*/ 2>/dev/null | wc -l)" "$N" "語意分群場數"

  echo "===== [4/7] 評估索引 $(date +%T) ====="
  env HULL_ROOT=$PWD/data/eval/srp_hull_mv2_v12_am1 CAPTURES_ROOT=$PWD/data/captures_fast \
    $PY srp/stage2_instances/build_vis_index_v2.py $SCENES >"$LOG/${G}_4_visindex.log" 2>&1
  echo "  exit=$?"
  need "$(ls data/eval/srp_hull_mv2_v12_am1/${G}[3456]_scene*/vis_index_12v_v2.npz 2>/dev/null | wc -l)" "$N" "評估索引數"

  echo "===== [5/7] 產配對特徵 + GT 標籤 $(date +%T) ====="
  env BASE_ROOT=$SEM HULL_ROOT_NAME=srp_hull_mv2_v12_am1 MV2_ROOT=mobilesamv2_fast \
      CAPTURES_ROOT=$PWD/data/captures_fast SAM_ROOT=$PWD/data/eval/mobilesamv2_fast \
    $PY srp/stage2_instances/diag_nest_signal.py --inst-root $SEM \
        --scenes $SCF --tag $G >"$LOG/${G}_5_pairs.log" 2>&1
  echo "  exit=$?  配對數: $(( $(wc -l < srp/stage2_instances/diag_nest_signal_${G}_pairs.csv) - 1 ))"
  grep -E "3D 連通相鄰對|同物體對" "$LOG/${G}_5_pairs.log" | sed 's/^/    /'

  echo "===== [6/7] 用 stkb 訓練的模型預測本組機率 $(date +%T) ====="
  env BASE_ROOT=$SEM HULL_ROOT_NAME=srp_hull_mv2_v12_am1 \
    $PY srp/stage2_instances/gbm_pair_score_heldout.py \
       --train-pairs diag_nest_signal_base_pairs.csv \
       --test-pairs diag_nest_signal_${G}_pairs.csv \
       --out pair_score_gbm_${G}.csv >"$LOG/${G}_6_gbm.log" 2>&1
  echo "  exit=$?"; sed -n '/^訓練:/,/一致性檢查/p' "$LOG/${G}_6_gbm.log" | sed 's/^/    /'

  echo "===== [7/7] 合併 + 評估 $(date +%T) ====="
  # 手工規則:SP60 θ=0.40、SP99 θ=0.60
  for SP in 60 99; do
    case $SP in 60) V=0.6; T=0.4; TAG=40 ;; 99) V=0.99; T=0.6; TAG=60 ;; esac
    env OUT_SUFFIX="_${G}SP$SP" BASE_ROOT="$SEM" HULL_ROOT_NAME="srp_hull_mv2_v12_am1" \
        MV2_ROOT="mobilesamv2_fast" CAPTURES_ROOT=$PWD/data/captures_fast \
        SAM_ROOT=$PWD/data/eval/mobilesamv2_fast SPAN_THR=$V THETAS=0.0,$T \
      $PY srp/stage2_instances/merge_div_guard.py $SCENES >"$LOG/${G}_7_merge_SP$SP.log" 2>&1
    for TT in 0 $TAG; do
      env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
          --inst-root "srp_hull_divB_t${TT}_${G}SP$SP" --hull-root srp_hull_mv2_v12_am1 \
          >"$LOG/${G}_7_eval_SP${SP}_t$TT.log" 2>&1
      ROW=$(grep '^| all |' "$LOG/${G}_7_eval_SP${SP}_t$TT.log" || true)
      if [ -z "$ROW" ]; then echo "    [FAIL] ${G} SP$SP t$TT"; else echo "    [ok] ${G} SP$SP t$TT  $ROW"; fi
    done
  done
  # GBM:P=0.3/0.5/0.7/0.9,θ=1.01(守衛失效,已驗證)
  for PP in 30 50 70 90; do
    env OUT_SUFFIX="_${G}GBM$PP" BASE_ROOT="$SEM" HULL_ROOT_NAME="srp_hull_mv2_v12_am1" \
        MV2_ROOT="mobilesamv2_fast" CAPTURES_ROOT=$PWD/data/captures_fast \
        SAM_ROOT=$PWD/data/eval/mobilesamv2_fast PROB_THR=0.$PP THETAS=0.0,1.01 \
        PAIR_SCORE=pair_score_gbm_${G}.csv \
      $PY srp/stage2_instances/merge_gbm_guard.py $SCENES >"$LOG/${G}_7_merge_GBM$PP.log" 2>&1
    for TT in 0 101; do
      env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
          --inst-root "srp_hull_divB_t${TT}_${G}GBM$PP" --hull-root srp_hull_mv2_v12_am1 \
          >"$LOG/${G}_7_eval_GBM${PP}_t$TT.log" 2>&1
      ROW=$(grep '^| all |' "$LOG/${G}_7_eval_GBM${PP}_t$TT.log" || true)
      if [ -z "$ROW" ]; then echo "    [FAIL] ${G} GBM$PP t$TT"; else echo "    [ok] ${G} GBM$PP t$TT  $ROW"; fi
    done
  done

  echo "===== $G θ=0 一致性檢查 $(date +%T) ====="
  $PY - "$G" "$SEM" "$N" <<'PYEOF'
import sys, numpy as np
from pathlib import Path
G,SEM,N=sys.argv[1],sys.argv[2],int(sys.argv[3])
E=Path("data/eval")
scenes=[l.strip() for l in open(f"srp/nk_lowel/scenes_{G}.txt") if l.strip()]
for suf in [f"{G}SP60",f"{G}SP99"]+[f"{G}GBM{p}" for p in (30,50,70,90)]:
    bad=0; n=0
    for sc in scenes:
        try:
            a=np.load(E/SEM/sc/"instances.npz")["labels"]
            b=np.load(E/f"srp_hull_divB_t0_{suf}"/sc/"instances.npz")["labels"]
        except Exception: continue
        n+=1
        ka=np.unique(a[a>0]); kb=np.unique(b[b>0])
        if len(ka)!=len(kb): bad+=1; continue
        m={}; ok=True
        for k in ka:
            vs=np.unique(b[a==k]); vs=vs[vs>0]
            if len(vs)!=1: ok=False; break
            m[int(k)]=int(vs[0])
        if not ok or len(set(m.values()))!=len(ka): bad+=1
    good=(bad==0 and n==N)
    print(f"  {suf}: 比對 {n}/{N} 場,分割結構不同 = {bad}  {'✓ 通過' if good else '✗ 失敗'}")
PYEOF
  echo "# $G 完成 $(date '+%F %T')"
done

echo ""
echo "############################################################"
echo "# 順便:重壓 stkb 的 1562 個 hull 回收空間 $(date +%T)"
echo "############################################################"
$PY srp/stage2_instances/add_surface_mask_v2.py stkb3 stkb4 stkb5 stkb6 \
    --root srp_hull_mv2_v12_am1 --recompress-only >"$LOG/stkb_recompress.log" 2>&1
echo "  exit=$?"; tail -4 "$LOG/stkb_recompress.log" | sed 's/^/    /'
echo ""
echo "===== 全部完成 $(date '+%F %T') ====="
df -h /home/cho | tail -1 | awk '{print "  磁碟:可用 "$4" (已用 "$5")"}'
