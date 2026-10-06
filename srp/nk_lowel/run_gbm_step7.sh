#!/bin/bash
# run_gbm_step7.sh — 補跑 nb/occb 的步驟 7 GBM 部分(步驟 6 修好後)。
# ★ 新檔。run_nb_occb.sh 的步驟 6 因為 train/test 來自不同 semcluster root 而失敗
#   (gbm_pair_score_heldout.py 原本只支援單一全域 BASE_ROOT),已加
#   --train-base-root / --test-base-root 修好。本腳本只跑該組的 GBM 合併+評估。
# 用法: ./run_gbm_step7.sh <occb|nb>
set -u
cd /home/cho/webots_program
G="${1:?需要 occb 或 nb}"
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_nbocc
SCF=srp/nk_lowel/scenes_$G.txt
N=$(wc -l < $SCF); SCENES=$(cat $SCF)
SEM=srp_hull_semcluster_reNNfpSd_am1_$G
echo "===== $G($N 場)GBM 合併+評估  $(date '+%F %T') ====="
for PP in 30 50 70 90; do
  env OUT_SUFFIX="_${G}GBM$PP" BASE_ROOT="$SEM" HULL_ROOT_NAME="srp_hull_mv2_v12_am1" \
      MV2_ROOT="mobilesamv2_fast" CAPTURES_ROOT=$PWD/data/captures_fast \
      SAM_ROOT=$PWD/data/eval/mobilesamv2_fast PROB_THR=0.$PP THETAS=0.0,1.01 \
      PAIR_SCORE=pair_score_gbm_${G}.csv \
    $PY srp/stage2_instances/merge_gbm_guard.py $SCENES >"$LOG/${G}_7b_merge_GBM$PP.log" 2>&1
  echo "  PROB_THR=0.$PP  [fail]=$(grep -c '^\[fail\]' "$LOG/${G}_7b_merge_GBM$PP.log")  產出=$(ls -d data/eval/srp_hull_divB_t101_${G}GBM$PP/*_scene*/ 2>/dev/null | wc -l)/$N"
  grep -E 'Traceback|Error' "$LOG/${G}_7b_merge_GBM$PP.log" | head -2
  for TT in 0 101; do
    env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
        --inst-root "srp_hull_divB_t${TT}_${G}GBM$PP" --hull-root srp_hull_mv2_v12_am1 \
        >"$LOG/${G}_7b_eval_GBM${PP}_t$TT.log" 2>&1
    ROW=$(grep '^| all |' "$LOG/${G}_7b_eval_GBM${PP}_t$TT.log" || true)
    if [ -z "$ROW" ]; then echo "    [FAIL] $G GBM$PP t$TT(無 all 列)"; else echo "    [ok] $G GBM$PP t$TT  $ROW"; fi
  done
done
echo "===== $G θ=0 一致性檢查(div clip 修好後)$(date +%T) ====="
$PY - "$G" "$SEM" "$N" <<'PYEOF'
import sys, numpy as np
from pathlib import Path
G,SEM,N=sys.argv[1],sys.argv[2],int(sys.argv[3])
E=Path("data/eval")
scenes=[l.strip() for l in open(f"srp/nk_lowel/scenes_{G}.txt") if l.strip()]
for suf in [f"{G}GBM{p}" for p in (30,50,70,90)]:
    bad=0; n=0; badsc=[]
    for sc in scenes:
        try:
            a=np.load(E/SEM/sc/"instances.npz")["labels"]
            b=np.load(E/f"srp_hull_divB_t0_{suf}"/sc/"instances.npz")["labels"]
        except Exception: continue
        n+=1
        ka=np.unique(a[a>0]); kb=np.unique(b[b>0])
        ok=True
        if len(ka)!=len(kb): ok=False
        else:
            m={}
            for k in ka:
                vs=np.unique(b[a==k]); vs=vs[vs>0]
                if len(vs)!=1: ok=False; break
                m[int(k)]=int(vs[0])
            if ok and len(set(m.values()))!=len(ka): ok=False
        if not ok: bad+=1; badsc.append(sc)
    good=(bad==0 and n==N)
    print(f"  {suf}: 比對 {n}/{N} 場,分割結構不同 = {bad}  {'✓ 通過' if good else '✗ 失敗'}"
          + (f"  例:{badsc[:3]}" if badsc else ""))
PYEOF
echo "===== $G 完成 $(date '+%F %T') ====="
