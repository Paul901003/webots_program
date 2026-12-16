#!/usr/bin/env bash
# real_r7_p2_docker_v3.sh — ＝v2 加開視窗（SPEC_R8 §4.2）：-e DISPLAY、掛 /tmp/.X11-unix；可選環境變數 DOCKER_NAME＝容器名（給背景 RViz 之後 docker stop 用）。★ 新檔（2026-12-15），v2 不動。
#   主機需先 xhost +local:（使用者執行，結束後 xhost -local:）。
# 原說明（v2）：real_r7_p2_docker_v2.sh — ＝v1 另掛主機 ~/.pyenv/versions/3.10.10（SPEC_R7 §15.5）。★ 新檔，v1 不動。
#   原因（3090 import 測試）：主機 webots_visual_hull/bin/python → /home/cho/.pyenv/versions/3.10.10/bin/python，映像內 3.10.10 無此檔 → webots_visual_hull、mvsa「No such file」。
# 原說明：SPEC_R7 §15：在 3090 容器 llm-arm-jazzy-py310c 內執行指令，掛主機感知環境＋GPU。★ 新檔（2026-12-15）。
# 用法（3090 主機）：bash real_r7_p2_docker.sh <容器內要跑的指令…>      例：bash real_r7_p2_docker.sh bash /path/r7_p2_import_test.sh
# GPU：Docker 29.10.1 的 --gpus all 報「AMD CDI spec not found」；改用 CDI（/etc/cdi/nvidia.yaml，nvidia-ctk 1.19.0 產生）--device nvidia.com/gpu=all（實測 nvidia-smi 看得到 RTX 3090）。
# 掛載（容器內同路徑）：見 SPEC_R7 §15.2 表；主機 3.10.10 本體不掛（主機 webots_visual_hull 用映像內 3.10.10，待驗證→import 測試）。
set -euo pipefail
[ "$(hostname)" = "neaf-3090" ] || { echo "不是 neaf-3090，停"; exit 1; }
H=/home/cho
for p in $H/webots_program_arm $H/webots_program $H/webots_program_arm/ros2_ws/install $H/.pyenv/versions/3.8.10 $H/.pyenv/versions/3.10.10 \
         $H/.pyenv/versions/3.8.10/envs/grounded_sam $H/.pyenv/versions/3.10.10/envs/webots_visual_hull $H/.venvs/mvsa $H/mvsanywhere $H/.cache; do
  [ -e "$p" ] || { echo "缺 $p，停"; exit 1; }; done
[ -n "${DISPLAY:-}" ] || { echo "沒有 DISPLAY，停"; exit 1; }
NAMEOPT=(); [ -n "${DOCKER_NAME:-}" ] && NAMEOPT=(--name "$DOCKER_NAME")
exec sudo docker run --rm -i --network host --device nvidia.com/gpu=all --shm-size=8g "${NAMEOPT[@]}" \
  -e DISPLAY="$DISPLAY" -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v $H/webots_program_arm:$H/webots_program_arm \
  -v $H/webots_program:$H/webots_program \
  -v $H/webots_program_arm/ros2_ws:$H/webots_program/ros2_ws \
  -v $H/.pyenv/versions/3.8.10:$H/.pyenv/versions/3.8.10 \
  -v $H/.pyenv/versions/3.10.10:$H/.pyenv/versions/3.10.10 \
  -v $H/.pyenv/versions/3.8.10/envs/grounded_sam:$H/.pyenv/versions/grounded_sam \
  -v $H/.pyenv/versions/3.10.10/envs/webots_visual_hull:$H/.pyenv/versions/webots_visual_hull \
  -v $H/.venvs:$H/.venvs \
  -v $H/mvsanywhere:$H/mvsanywhere \
  -v $H/.cache:$H/.cache \
  llm-arm-jazzy-py310c "$@"
