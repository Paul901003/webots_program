#!/bin/bash
# run_c1_pooled_merge.sh — C1:混合訓練 V0 的機率 vs 現行模型,掃 PROB_THR,量
#   「找到率 / 過切/物體 / 沒分開率」三個端到端指標。
#
# ★ 新檔(2026-10-10)。不改任何既有腳本、不覆寫任何既有 root(新後綴 PL = pooled)。
#
# 唯一變因:配對機率的來源
#   現行 = pair_score_gbm_{heldout,occb,nb}.csv  (293 場 stkb 訓練的單一模型)
#   混合 = pair_score_pooled_{stkb,occb,nb}.csv  (4669 場三組混合,5-fold OOF,V0 無加權)
# 其餘逐項對齊既有三個 GBM root 的 build_meta:
#   hull=srp_hull_mv2_v12_am1、src=srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}、
#   遮罩=mobilesamv2_fast、12 視角 A-3、θ=1.01(守衛失效)、特徵集 B_order_invariant_11
#
# 場景母體(與既有 ③ GBM 完全相同,共 4604 場):
#   stkb = scenes_stkb_heldout1268.txt(1268;★ 排除 293 場訓練集)
#   occb = scenes_occb.txt(1640)   nb = scenes_nb.txt(1696)
#
# θ=1.01 的理由:group_div 已 clip 到 [0,1](merge_gbm_guard.py:81)→ div>=1.01 恆 False
#   → 沒有群被判「完整」→ 守衛 if has[ra] and has[rb] 永不成立 → 守衛完全失效。
#   既有三個 GBM root 就是這個設定;旋鈕只剩 PROB_THR 一個。
# 另跑一次 θ=0 作一致性檢查(與 PROB_THR 無關,只做一次):θ=0 時所有群都「完整」
#   → 守衛拒絕所有合併 → 必須與未合併的 semcluster 逐場分割結構相同,否則實驗作廢。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_c1
HULL=srp_hull_mv2_v12_am1
PPS="30 40 50 60 70 80 90"

run_merge() {   # $1=組 $2=BASE_ROOT $3=場景清單 $4=OUT_SUFFIX $5=PAIR_SCORE $6=PROB_THR $7=THETAS
  env OUT_SUFFIX="$4" BASE_ROOT="$2" HULL_ROOT_NAME="$HULL" MV2_ROOT=mobilesamv2_fast \
      CAPTURES_ROOT="$PWD/data/captures_fast" SAM_ROOT="$PWD/data/eval/mobilesamv2_fast" \
      PROB_THR="$6" THETAS="$7" PAIR_SCORE="$5" \
    $PY srp/stage2_instances/merge_gbm_guard.py $(cat "$3") >"$LOG/merge_$4_$6.log" 2>&1
  echo "    exit=$?  [fail]=$(grep -c '^\[fail\]' "$LOG/merge_$4_$6.log")"
  grep -E 'Traceback|Error|raise' "$LOG/merge_$4_$6.log" | head -2
}

run_eval() {    # $1=inst-root
  env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
      --inst-root "$1" --hull-root "$HULL" >"$LOG/eval_$1.log" 2>&1
  local rc=$?
  local row; row=$(grep '^| all |' "$LOG/eval_$1.log" || true)
  if [ -z "$row" ]; then echo "    [FAIL] $1  exit=$rc(無 all 列)";
  else echo "    [ok] $1  $row"; fi
}

echo "===== [0] 前置檢查  $(date +%T) ====="
for f in srp/stage2_instances/pair_score_pooled_stkb.csv \
         srp/stage2_instances/pair_score_pooled_occb.csv \
         srp/stage2_instances/pair_score_pooled_nb.csv \
         srp/nk_lowel/scenes_stkb_heldout1268.txt \
         srp/nk_lowel/scenes_occb.txt srp/nk_lowel/scenes_nb.txt; do
  [ -f "$f" ] || { echo "  [FAIL] 缺 $f"; exit 1; }
  echo "  ✓ $f  ($(wc -l < "$f") 行)"
done

echo "===== [1] 混合訓練 V0:21 個 root(7 PROB_THR × 3 組),θ=1.01  $(date +%T) ====="
for PP in $PPS; do
  V=0.$PP
  echo "  --- PROB_THR=$V  $(date +%T)"
  run_merge stkb srp_hull_semcluster_reNNfpSd_am1_stkb srp/nk_lowel/scenes_stkb_heldout1268.txt \
            "_PL$PP" pair_score_pooled_stkb.csv "$V" 1.01
  run_merge occb srp_hull_semcluster_reNNfpSd_am1_occb srp/nk_lowel/scenes_occb.txt \
            "_occbPL$PP" pair_score_pooled_occb.csv "$V" 1.01
  run_merge nb   srp_hull_semcluster_reNNfpSd_am1_nb   srp/nk_lowel/scenes_nb.txt \
            "_nbPL$PP" pair_score_pooled_nb.csv "$V" 1.01
done

echo "===== [2] 評估混合訓練的 21 個 root  $(date +%T) ====="
for PP in $PPS; do
  for R in "srp_hull_divB_t101_PL$PP" "srp_hull_divB_t101_occbPL$PP" "srp_hull_divB_t101_nbPL$PP"; do
    run_eval "$R"
  done
done

echo "===== [3] 評估現行模型既有的 12 個 root(0.3/0.5/0.7/0.9 × 3 組)  $(date +%T) ====="
echo "  (root 已存在,只重跑評估以保證與 [2] 用同一版腳本、同一 hull root)"
for PP in 30 50 70 90; do
  for R in "srp_hull_divB_t101_GBMtest$PP" "srp_hull_divB_t101_occbGBM$PP" "srp_hull_divB_t101_nbGBM$PP"; do
    [ -d "data/eval/$R" ] && run_eval "$R" || echo "    [skip] $R 不存在"
  done
done

echo "===== [4] θ=0 一致性檢查(PROB_THR=0.70,只做一次)  $(date +%T) ====="
run_merge stkb srp_hull_semcluster_reNNfpSd_am1_stkb srp/nk_lowel/scenes_stkb_heldout1268.txt \
          "_PLCHK" pair_score_pooled_stkb.csv 0.70 0.0
run_merge occb srp_hull_semcluster_reNNfpSd_am1_occb srp/nk_lowel/scenes_occb.txt \
          "_occbPLCHK" pair_score_pooled_occb.csv 0.70 0.0
run_merge nb   srp_hull_semcluster_reNNfpSd_am1_nb   srp/nk_lowel/scenes_nb.txt \
          "_nbPLCHK" pair_score_pooled_nb.csv 0.70 0.0
$PY - <<'PYEOF'
import numpy as np
from pathlib import Path
E = Path("data/eval")
CASES = [("stkb", "srp_hull_semcluster_reNNfpSd_am1_stkb", "srp_hull_divB_t0_PLCHK",
          "srp/nk_lowel/scenes_stkb_heldout1268.txt"),
         ("occb", "srp_hull_semcluster_reNNfpSd_am1_occb", "srp_hull_divB_t0_occbPLCHK",
          "srp/nk_lowel/scenes_occb.txt"),
         ("nb", "srp_hull_semcluster_reNNfpSd_am1_nb", "srp_hull_divB_t0_nbPLCHK",
          "srp/nk_lowel/scenes_nb.txt")]
allok = True
for gname, base, chk, lst in CASES:
    scenes = [l.strip() for l in open(lst) if l.strip()]
    bad = miss = n = 0
    for sc in scenes:
        try:
            a = np.load(E / base / sc / "instances.npz")["labels"]
            b = np.load(E / chk / sc / "instances.npz")["labels"]
        except Exception:
            miss += 1; continue
        n += 1
        ka = np.unique(a[a > 0]); kb = np.unique(b[b > 0])
        if len(ka) != len(kb):
            bad += 1; continue
        m = {}; ok = True
        for k in ka:
            vs = np.unique(b[a == k]); vs = vs[vs > 0]
            if len(vs) != 1: ok = False; break
            m[int(k)] = int(vs[0])
        if not ok or len(set(m.values())) != len(ka):
            bad += 1
    good = (bad == 0 and miss == 0 and n == len(scenes))
    allok &= good
    print(f"  {gname}: 比對 {n}/{len(scenes)} 場(缺檔 {miss}),分割結構不同 = {bad}  "
          f"{'✓ 通過' if good else '✗ 失敗,C1 作廢'}")
print("  ★ 一致性檢查整體:" + ("通過" if allok else "失敗 → 不可採用 C1 結果"))
PYEOF
echo "===== C1 全部完成 $(date +%T) ====="
