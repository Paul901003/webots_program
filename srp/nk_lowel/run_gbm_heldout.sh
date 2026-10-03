#!/bin/bash
# run_gbm_heldout.sh — 階段 B 的乾淨驗證:294 場訓練 → 1268 場完全未用過的 held-out。
# ★ 新檔。不碰任何既有 root。
# 為什麼:gbm_pair_score.py 的 OOF 在場景層級無洩漏,但【特徵集與超參數是在同一批 294 場上挑的】
#   (階段 A 的四判準、A/B 特徵集比較都在 294 場做),屬輕微選擇偏差。
#   stkb 全量 1562 場裡有 1268 場從頭到尾沒碰過 → 現成乾淨測試集。
# 基線免跑:srp_hull_divB_t40_FULL60 / t60_FULL99 已涵蓋全 1562 場,只需篩出 1268 場比較。
# θ:只跑 0.0(一致性檢查用)與 1.01(實測 GBM 的守衛完全失效,見 RESULT_pair_learnability_stageB.md)
# 輸出:srp_hull_divB_t{0,101}_HOGBM{30,50,70,90}(全新後綴)
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_heldout
BASE=srp_hull_semcluster_reNNfpSd_am1_stkb
HO=srp/nk_lowel/scenes_stkb_heldout1268.txt

echo "===== [1] 產 held-out 1268 場的配對與特徵  $(date +%T) ====="
env BASE_ROOT=$BASE HULL_ROOT_NAME=srp_hull_mv2_v12_am1 MV2_ROOT=mobilesamv2_fast \
    CAPTURES_ROOT=$PWD/data/captures_fast SAM_ROOT=$PWD/data/eval/mobilesamv2_fast \
  $PY srp/stage2_instances/diag_nest_signal.py --scenes $HO --tag heldout \
    >"$LOG/diag_nest_heldout.log" 2>&1
echo "  exit=$?  產出對數: $(( $(wc -l < srp/stage2_instances/diag_nest_signal_heldout_pairs.csv) - 1 ))"
grep -E "3D 連通相鄰對|同物體對|Traceback" "$LOG/diag_nest_heldout.log" | head -5

echo "===== [2] 訓練(294 場)→ 預測(1268 場)  $(date +%T) ====="
env BASE_ROOT=$BASE HULL_ROOT_NAME=srp_hull_mv2_v12_am1 \
  $PY srp/stage2_instances/gbm_pair_score_heldout.py \
    --train-pairs diag_nest_signal_base_pairs.csv \
    --test-pairs diag_nest_signal_heldout_pairs.csv \
    --out pair_score_gbm_heldout.csv >"$LOG/gbm_heldout.log" 2>&1
echo "  exit=$?"
sed -n '/^訓練:/,$p' "$LOG/gbm_heldout.log" | head -30

echo "===== [3] 合併 1268 場,PROB_THR=0.3/0.5/0.7/0.9  $(date +%T) ====="
SCENES=$(cat $HO)
for PP in 30 50 70 90; do
  V=0.$PP
  env OUT_SUFFIX="_HOGBM$PP" BASE_ROOT="$BASE" HULL_ROOT_NAME="srp_hull_mv2_v12_am1" \
      MV2_ROOT="mobilesamv2_fast" CAPTURES_ROOT=$PWD/data/captures_fast \
      SAM_ROOT=$PWD/data/eval/mobilesamv2_fast \
      PROB_THR=$V THETAS=0.0,1.01 PAIR_SCORE=pair_score_gbm_heldout.csv \
      $PY srp/stage2_instances/merge_gbm_guard.py $SCENES >"$LOG/merge_HOGBM$PP.log" 2>&1
  echo "  PROB_THR=$V  [fail]=$(grep -c '^\[fail\]' "$LOG/merge_HOGBM$PP.log")  "\
"產出=$(ls -d data/eval/srp_hull_divB_t101_HOGBM$PP/*_scene*/ 2>/dev/null | wc -l)/1268"
  grep -E 'Traceback|Error' "$LOG/merge_HOGBM$PP.log" | head -2
  for T in 0 101; do
    env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
        --inst-root "srp_hull_divB_t${T}_HOGBM$PP" --hull-root srp_hull_mv2_v12_am1 \
        >"$LOG/eval_HOGBM${PP}_t$T.log" 2>&1
    ROW=$(grep '^| all |' "$LOG/eval_HOGBM${PP}_t$T.log" || true)
    if [ -z "$ROW" ]; then echo "    [FAIL] HOGBM$PP t$T(無 all 列)"; else echo "    [ok] HOGBM$PP t$T  $ROW"; fi
  done
done

echo "===== [4] θ=0 一致性檢查(應與未合併 semcluster 逐場相同)$(date +%T) ====="
$PY - <<'PYEOF'
import numpy as np
from pathlib import Path
E=Path("data/eval"); BASE="srp_hull_semcluster_reNNfpSd_am1_stkb"
scenes=[l.strip() for l in open("srp/nk_lowel/scenes_stkb_heldout1268.txt") if l.strip()]
for PP in (30,50,70,90):
    bad=0; n=0
    for sc in scenes:
        try:
            a=np.load(E/BASE/sc/"instances.npz")["labels"]
            b=np.load(E/f"srp_hull_divB_t0_HOGBM{PP}"/sc/"instances.npz")["labels"]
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
    ok=(bad==0 and n==len(scenes))
    print(f"  HOGBM{PP}: 比對 {n}/{len(scenes)} 場,分割結構不同 = {bad}  {'✓ 通過' if ok else '✗ 失敗,實驗作廢'}")
PYEOF
echo "===== 全部完成 $(date +%T) ====="
