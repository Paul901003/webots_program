#!/bin/bash
# gso_go.sh n|p|<序號> — 叫 worlds/gso_review2.wbt 的 gso_review_sup2 切換物體（寫 data/assets/gso/_review_cmd）。★ 新檔 2026-12-09。
[ -n "$1" ] || { echo "用法：gso_go.sh n | p | <序號 1–194>"; exit 1; }
echo "$1" > /home/cho/webots_program/data/assets/gso/_review_cmd
