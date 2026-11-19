#!/bin/bash
# run_v3_chunks.sh — on_rule_v3 GT 端續跑（2026-11-17，使用者「好」）。前次 v3_gt_all 因同時跑兩支、v2 程序長到 18.9 GB 觸發 OOM 中斷（1557/4898）。
# 剩 3341 場切成每 100 場一個 chunk（清單在 logs/v3_chunks/），每 chunk 一個新程序、記憶體上限 6 GB（ulimit -v），一次只跑一支。
# 輸出 on_v2_runs/v3_gt_resume_cNN.jsonl；某 chunk 失敗即停。第一次跑 chunk 00 於第 64 場 MemoryError（缺 gc），on_rule_v3 加每場 gc 後重跑。
cd "$(dirname "$0")/.."
for f in logs/v3_chunks/v3_chunk_*.txt; do
  n=$(basename "$f" .txt | sed 's/v3_chunk_//')
  echo "=== chunk $n $(date +%T)" >> logs/run_v3_chunks_master.log
  ( ulimit -v 6000000; ./on_rule_v3.py --mode gt --out "v3_gt_resume_c$n" $(cat "$f") ) > "logs/v3_chunks/c$n.log" 2>&1
  rc=$?
  echo "rc=$rc $(grep -c '^\[' logs/v3_chunks/c$n.log) 場" >> logs/run_v3_chunks_master.log
  [ $rc -ne 0 ] && { echo "chunk $n 失敗，停止" >> logs/run_v3_chunks_master.log; exit 1; }
done
echo ALLDONE >> logs/run_v3_chunks_master.log
