#!/bin/bash
# 真值補建補跑(2026-12-18):原 4 份中 2 份被 OOM 砍;改每 50 場開新程式、最多 2 支同時,記錄每批最大記憶體。
cd /home/cho/webots_program
T=data/eval/mv2bg_partition/_logs/full_20261218
xargs -n 50 -P 2 sh -c '/usr/bin/time -f "BATCH maxrss_kb %M wall %e" srp/stage4_probe/build_mesh_owner_bgonly.py "$@"' _ < $T/owner_rest.txt > $T/owner_rest.log 2>&1
echo "EXIT $?" >> $T/owner_rest.log
