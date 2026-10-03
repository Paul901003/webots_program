#!/bin/bash
# run_spanthr_sweep.sh — 掃 divB 的 SPAN_THR(候選邊門檻)× θ(完整度守衛門檻),各畫完整取捨曲線。
# ★ 新檔。divB 演算法完全不變,只是把原本寫死的 SPAN_THR=0.6 用 env 掃。
# 目的:分辨「調高 SPAN_THR 讓沒分開率變好」是真改善,還是只是沿同一條曲線往未合併端滑。
#   → 必須對每個 SPAN_THR 各掃一次 θ,在可比操作點比;單點比較無意義。
# θ 掃到兩端(讀 guarded_union_find 邏輯):
#   θ=0    → 所有群都「完整」→ 每條邊兩端都含完整群 → 全拒絕 → 完全不合併 = 語意分群本身
#   θ=1.01 → 沒有群「完整」→ 守衛從不拒絕 → 候選邊全部合併 = 該 SPAN_THR 的最大合併端
# 內建一致性檢查:三組在 θ=0 必須與未合併的 semcluster 逐場 labels 完全相同,否則實驗作廢。
# 輸出:srp_hull_div{A,B}_t{0,20,...,80,101}_SP{60,90,99}(全新後綴,不碰既有 root)
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
SCENES=$(cat srp/nk_lowel/scenes_common294.txt)
THETAS=0.0,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.01
TAGS="0 20 30 40 50 60 70 80 101"
BASE=srp_hull_semcluster_reNNfpSd_am1_stkb
LOG=srp/nk_lowel/logs_spanthr

for SP in 60 90 99; do
  case $SP in 60) V=0.6 ;; 90) V=0.9 ;; 99) V=0.99 ;; esac
  echo "===== merge SPAN_THR=$V  θ=$THETAS  $(date +%T) ====="
  env OUT_SUFFIX="_SP$SP" BASE_ROOT="$BASE" HULL_ROOT_NAME="srp_hull_mv2_v12_am1" \
      MV2_ROOT="mobilesamv2_fast" CAPTURES_ROOT=$PWD/data/captures_fast \
      SAM_ROOT=$PWD/data/eval/mobilesamv2_fast \
      SPAN_THR=$V THETAS=$THETAS \
      $PY srp/stage2_instances/merge_div_guard.py $SCENES >"$LOG/merge_SP$SP.log" 2>&1
  echo "  [fail] 行數: $(grep -c '^\[fail\]' "$LOG/merge_SP$SP.log")"
  grep '^\[fail\]' "$LOG/merge_SP$SP.log" | head -3
  for T in $TAGS; do
    env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
        --inst-root "srp_hull_divB_t${T}_SP$SP" --hull-root srp_hull_mv2_v12_am1 \
        >"$LOG/eval_SP${SP}_t$T.log" 2>&1 \
      && echo "  [ok] SP$SP t$T  $(grep '^| all |' "$LOG/eval_SP${SP}_t$T.log")" \
      || echo "  [FAIL] SP$SP t$T"
  done
done

echo "===== θ=0 一致性檢查(應與未合併 semcluster 逐場 labels 完全相同)$(date +%T) ====="
$PY - <<'PYEOF'
import numpy as np
from pathlib import Path
E=Path("data/eval"); BASE="srp_hull_semcluster_reNNfpSd_am1_stkb"
scenes=[l.strip() for l in open("srp/nk_lowel/scenes_common294.txt") if l.strip()]
for SP in (60,90,99):
    bad=0; n=0
    for sc in scenes:
        try:
            a=np.load(E/BASE/sc/"instances.npz")["labels"]
            b=np.load(E/f"srp_hull_divB_t0_SP{SP}"/sc/"instances.npz")["labels"]
        except Exception: continue
        n+=1
        # 群編號可能重編,比「分組結構」而非 label 值:兩邊的分割是否相同
        ka=np.unique(a[a>0]); kb=np.unique(b[b>0])
        if len(ka)!=len(kb): bad+=1; continue
        # 建 a->b 的對應,檢查是否為一對一
        m={}
        ok=True
        for k in ka:
            vs=np.unique(b[a==k])
            vs=vs[vs>0]
            if len(vs)!=1: ok=False; break
            m[int(k)]=int(vs[0])
        if not ok or len(set(m.values()))!=len(ka): bad+=1
    print(f"  SP{SP}: 比對 {n} 場,分割結構不同的場數 = {bad}  {'✓ 通過' if bad==0 else '✗ 失敗,實驗作廢'}")
PYEOF
echo "===== 全部完成 $(date +%T) ====="
