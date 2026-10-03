#!/bin/bash
# run_spanthr_stkb1562.sh — 在【全量 stkb 1562 場】驗證 SPAN_THR 0.60 vs 0.99。
# ★ 新檔。divB 演算法不變,只掃 SPAN_THR × θ。不碰任何既有 root。
# 前情:
#   - stkb 294 場共同子集(NK 實驗用)已跑 0.60/0.90/0.99 → RESULT_divB_span_thr_sweep.md
#     結論:固定任一 θ,0.60→0.99 為 0 新增漏檢;建議 SP=0.99 θ=0.60(95.1%/0.099/12.7%)
#   - 舊 303 場已跑 0.60/0.99 → RESULT_divB_span_thr_old303.md
#     結論:安全性遷移成功(0 新增漏檢)但母體飽和看不出效益,建議維持 SP=0.60 θ=0.50
#   本腳本把 stkb 從 294 場擴到全量 1562 場,確認結論在完整母體上成立。
# 母體:1562 場(stkb3=204, stkb4=403, stkb5=390, stkb6=565);294 場子集完全包含在內。
# 前置已驗:hull.npz 1562/1562、vis_index_12v_v2.npz 1562/1562。
# stkb 的 GEX = 0 個(與舊 303 的 10.1% 不同),所以無任何排除。
# 本次只跑 0.60 / 0.99(0.90 已在 294 場子集跑過且略遜 0.99),控制時間。
# 輸出:srp_hull_div{A,B}_t{0,20,...,80,101}_FULL{60,99}(全新後綴)
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
SCENES=$(cat srp/nk_lowel/scenes_stkb1562.txt)
THETAS=0.0,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.01
TAGS="0 20 30 40 50 60 70 80 101"
BASE=srp_hull_semcluster_reNNfpSd_am1_stkb
LOG=srp/nk_lowel/logs_stkb1562

for SP in 60 99; do
  case $SP in 60) V=0.6 ;; 99) V=0.99 ;; esac
  echo "===== merge SPAN_THR=$V  θ=$THETAS  1562 場  $(date +%T) ====="
  env OUT_SUFFIX="_FULL$SP" BASE_ROOT="$BASE" HULL_ROOT_NAME="srp_hull_mv2_v12_am1" \
      MV2_ROOT="mobilesamv2_fast" CAPTURES_ROOT=$PWD/data/captures_fast \
      SAM_ROOT=$PWD/data/eval/mobilesamv2_fast \
      SPAN_THR=$V THETAS=$THETAS \
      $PY srp/stage2_instances/merge_div_guard.py $SCENES >"$LOG/merge_SP$SP.log" 2>&1
  echo "  [fail] 行數: $(grep -c '^\[fail\]' "$LOG/merge_SP$SP.log")"
  grep '^\[fail\]' "$LOG/merge_SP$SP.log" | head -3
  echo "  產出場數檢查: $(ls -d data/eval/srp_hull_divB_t60_FULL$SP/*_scene*/ 2>/dev/null | wc -l) / 1562"
  for T in $TAGS; do
    env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
        --inst-root "srp_hull_divB_t${T}_FULL$SP" --hull-root srp_hull_mv2_v12_am1 \
        >"$LOG/eval_SP${SP}_t$T.log" 2>&1 \
      && echo "  [ok] SP$SP t$T  $(grep '^| all |' "$LOG/eval_SP${SP}_t$T.log")" \
      || echo "  [FAIL] SP$SP t$T"
  done
done

echo "===== θ=0 一致性檢查(應與未合併 semcluster 分割結構逐場相同)$(date +%T) ====="
$PY - <<'PYEOF'
import numpy as np
from pathlib import Path
E=Path("data/eval"); BASE="srp_hull_semcluster_reNNfpSd_am1_stkb"
scenes=[l.strip() for l in open("srp/nk_lowel/scenes_stkb1562.txt") if l.strip()]
for SP in (60,99):
    bad=0; n=0
    for sc in scenes:
        try:
            a=np.load(E/BASE/sc/"instances.npz")["labels"]
            b=np.load(E/f"srp_hull_divB_t0_FULL{SP}"/sc/"instances.npz")["labels"]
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
    print(f"  SP{SP}: 比對 {n} 場,分割結構不同的場數 = {bad}  {'✓ 通過' if bad==0 else '✗ 失敗,實驗作廢'}")
PYEOF
echo "===== 全部完成 $(date +%T) ====="
