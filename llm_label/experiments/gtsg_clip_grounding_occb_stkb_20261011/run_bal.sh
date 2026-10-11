#!/bin/bash
set -eo pipefail
cd /home/cho/webots_program_arm
S=/tmp/claude-1000/-home-cho-webots-program-arm/65a3fbb6-866a-4ed9-821c-934b66f339b2/scratchpad
SC=$(cat $S/bal_scenes.txt)
step(){ local name=$1; shift; local t0=$(date +%s); echo "== $name start $(date +%T)"; "$@" 2>&1 | grep -v -iE "warn|deprecat|Loading weights" > $S/bal_$name.log; echo "== $name done $(date +%T) sec=$(( $(date +%s)-t0 ))"; }
step prep  ./llm_label/prep_gt_node_views.py $SC
step feats ./llm_label/node_clip_feats.py $SC
step extract ./llm_label/extract_target_noun.py $SC
step ground ./llm_label/ground_target.py $SC
echo ALL_DONE
