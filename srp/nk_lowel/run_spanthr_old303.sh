#!/bin/bash
# run_spanthr_old303.sh — 在【舊 303 場】(n3/n4/n5/occ3-5/stack3-5) 驗證 SPAN_THR 0.60 vs 0.99。
# ★ 新檔。divB 演算法不變,只掃 SPAN_THR × θ。不碰任何既有 root。
# 背景:stkb 294 場已證「固定任一 θ,SPAN_THR 0.60→0.99 為 0 新增漏檢」
#       (srp/stage2_instances/RESULT_divB_span_thr_sweep.md)。本腳本驗證是否可遷移到舊資料集。
# ⚠ 舊資料集【有 GEX 物體】(skillet_lid/windex_bottle/colored_wood_blocks/dice),stkb 是 0 個:
#    GT 端排除 + obj_of 落在 GEX 的群整個不計入過切(記憶 gex-swallows-groups-no-accounting)。
#    → 舊 303 的絕對數字不可與 stkb 直接比;但 SP60 vs SP99 在舊資料集內部的比較有效(GEX 處理相同)。
# ⚠ n3/n4/n5 是平放多物體、無堆疊 → on 對(沒分開率分母)只來自 occ/stack 組,報表要拆 n/occ/stack/all。
# 輸出:srp_hull_div{A,B}_t{0,20,...,80,101}_OLD{60,99}(全新後綴)
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
SCENES=$(cat srp/nk_lowel/scenes_old303.txt)
THETAS=0.0,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.01
TAGS="0 20 30 40 50 60 70 80 101"
BASE=srp_hull_semcluster_reNNfpSd_am1
LOG=srp/nk_lowel/logs_old303

for SP in 60 99; do
  case $SP in 60) V=0.6 ;; 99) V=0.99 ;; esac
  echo "===== merge SPAN_THR=$V  θ=$THETAS  $(date +%T) ====="
  env OUT_SUFFIX="_OLD$SP" BASE_ROOT="$BASE" HULL_ROOT_NAME="srp_hull_mv2_v12_am1" \
      MV2_ROOT="mobilesamv2_fast" CAPTURES_ROOT=$PWD/data/captures_fast \
      SAM_ROOT=$PWD/data/eval/mobilesamv2_fast \
      SPAN_THR=$V THETAS=$THETAS \
      $PY srp/stage2_instances/merge_div_guard.py $SCENES >"$LOG/merge_SP$SP.log" 2>&1
  echo "  [fail] 行數: $(grep -c '^\[fail\]' "$LOG/merge_SP$SP.log")"
  grep '^\[fail\]' "$LOG/merge_SP$SP.log" | head -3
  for T in $TAGS; do
    env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
        --inst-root "srp_hull_divB_t${T}_OLD$SP" --hull-root srp_hull_mv2_v12_am1 \
        >"$LOG/eval_SP${SP}_t$T.log" 2>&1 \
      && echo "  [ok] SP$SP t$T  $(grep '^| all |' "$LOG/eval_SP${SP}_t$T.log")" \
      || echo "  [FAIL] SP$SP t$T"
  done
done

echo "===== θ=0 一致性檢查(應與未合併 semcluster 分割結構逐場相同)$(date +%T) ====="
$PY - <<'PYEOF'
import numpy as np
from pathlib import Path
E=Path("data/eval"); BASE="srp_hull_semcluster_reNNfpSd_am1"
scenes=[l.strip() for l in open("srp/nk_lowel/scenes_old303.txt") if l.strip()]
for SP in (60,99):
    bad=0; n=0
    for sc in scenes:
        try:
            a=np.load(E/BASE/sc/"instances.npz")["labels"]
            b=np.load(E/f"srp_hull_divB_t0_OLD{SP}"/sc/"instances.npz")["labels"]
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
