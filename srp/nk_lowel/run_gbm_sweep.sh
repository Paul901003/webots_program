#!/bin/bash
# run_gbm_sweep.sh — 階段 B-2/B-3:用 GBM 機率取代 span_frac 當候選邊,掃 P × θ 並評估。
# ★ 新檔。不碰任何既有 root。
# 依據:RESULT_pair_learnability_stageA.md(配對 AUC 0.9007→0.9740,四判準全過)
#       gbm_pair_score.py 的 OOF 機率(OOF AUC 0.9738;P>0.3 時 prec 0.9276/rec 0.9800,
#       皆優於 span_frac>0.99 的 0.9079/0.9578)
# 判讀標準(先定):
#   - GBM 曲線整條在 SPAN_THR=0.99 左下方 → 訓練有用,值得接主線
#   - 兩線重疊/交錯 → 配對 AUC 的 +0.073 沒兌現成端到端改善(傳遞性吃掉),結案不採用
#   - θ=1.01(無守衛)若與有守衛一樣好 → 守衛可拿掉,管線簡化
# 輸出:srp_hull_divB_t{0,20,...,80,101}_GBM{30,50,70,90}(全新後綴)
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
SCENES=$(cat srp/nk_lowel/scenes_common294.txt)
THETAS=0.0,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.01
TAGS="0 20 30 40 50 60 70 80 101"
BASE=srp_hull_semcluster_reNNfpSd_am1_stkb
LOG=srp/nk_lowel/logs_gbm

for PP in 30 50 70 90; do
  V=0.$PP
  echo "===== merge PROB_THR=$V  θ=$THETAS  $(date +%T) ====="
  env OUT_SUFFIX="_GBM$PP" BASE_ROOT="$BASE" HULL_ROOT_NAME="srp_hull_mv2_v12_am1" \
      MV2_ROOT="mobilesamv2_fast" CAPTURES_ROOT=$PWD/data/captures_fast \
      SAM_ROOT=$PWD/data/eval/mobilesamv2_fast \
      PROB_THR=$V THETAS=$THETAS \
      $PY srp/stage2_instances/merge_gbm_guard.py $SCENES >"$LOG/merge_GBM$PP.log" 2>&1
  echo "  [fail] 行數: $(grep -c '^\[fail\]' "$LOG/merge_GBM$PP.log")"
  grep -E '^\[fail\]|Traceback' "$LOG/merge_GBM$PP.log" | head -3
  echo "  產出場數: $(ls -d data/eval/srp_hull_divB_t60_GBM$PP/*_scene*/ 2>/dev/null | wc -l) / 294"
  for T in $TAGS; do
    env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
        --inst-root "srp_hull_divB_t${T}_GBM$PP" --hull-root srp_hull_mv2_v12_am1 \
        >"$LOG/eval_GBM${PP}_t$T.log" 2>&1
    ROW=$(grep '^| all |' "$LOG/eval_GBM${PP}_t$T.log" || true)
    # ★ match_eval_v2 在找不到場景時 exit 0 且不寫 all 列 → 必須檢查列非空,不能只看 exit code
    if [ -z "$ROW" ]; then echo "  [FAIL] GBM$PP t$T(評估沒有 all 列,見 log)"; else echo "  [ok] GBM$PP t$T  $ROW"; fi
  done
done

echo "===== θ=0 一致性檢查(應與未合併 semcluster 分割結構逐場相同)$(date +%T) ====="
$PY - <<'PYEOF'
import numpy as np
from pathlib import Path
E=Path("data/eval"); BASE="srp_hull_semcluster_reNNfpSd_am1_stkb"
scenes=[l.strip() for l in open("srp/nk_lowel/scenes_common294.txt") if l.strip()]
for PP in (30,50,70,90):
    bad=0; n=0
    for sc in scenes:
        try:
            a=np.load(E/BASE/sc/"instances.npz")["labels"]
            b=np.load(E/f"srp_hull_divB_t0_GBM{PP}"/sc/"instances.npz")["labels"]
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
    # ★ 0 場比對不能算通過(先前就是這樣假通過的)
    ok = (bad == 0 and n == len(scenes))
    print(f"  GBM{PP}: 比對 {n}/{len(scenes)} 場,分割結構不同 = {bad}  "
          f"{'✓ 通過' if ok else '✗ 失敗,實驗作廢'}")
PYEOF
echo "===== 全部完成 $(date +%T) ====="
