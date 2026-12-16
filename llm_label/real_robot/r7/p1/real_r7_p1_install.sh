#!/usr/bin/env bash
# real_r7_p1_install.sh — SPEC_R7 §8 P1：在 3090 建感知環境並放程式。★ 新檔（2026-12-15）。在 3090 執行：bash real_r7_p1_install.sh
# 與本腳本同目錄需有：code.tar code_sha256.txt req_grounded_sam.txt req_webots_visual_hull.txt req_mvsa_extra.txt
# 步驟（任何一步失敗就停；目標環境已存在就停，不覆蓋）：
#   0 前檢：主機名、pyenv＋pyenv-virtualenv、nvcc 12.6、三個環境與 ~/webots_program、~/mvsanywhere 都不存在；列出 code.tar 會蓋掉的 webots_program_arm 既有檔（內容不同者），等 Enter
#   1 pyenv install 3.8.10、3.10.10（-s：已裝就跳過）
#   2 pyenv virtualenv 3.8.10 grounded_sam；3.10.10 webots_visual_hull；pip install --no-deps -r（torch 走官方 cu121／cu124 索引）
#   3 ~/.venvs/mvsa＝webots_visual_hull 的 python -m venv，加 .pth 指向 webots_visual_hull site-packages（同本機），pip install --no-deps -r req_mvsa_extra.txt
#   4 tar -xf code.tar -C /，sha256sum -c code_sha256.txt
#   5 試 import：torch.cuda（兩版）、torchhull（JIT 用 nvcc 12.6 編譯）
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; LOG="$D/p1_install_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1
echo "== 0 前檢"; hostname; [ "$(hostname)" = "neaf-3090" ] || { echo "不是 neaf-3090，停"; exit 1; }
export PYENV_ROOT="$HOME/.pyenv"; export PATH="$PYENV_ROOT/bin:$PATH"; eval "$(pyenv init -)"
pyenv virtualenv --version >/dev/null 2>&1 || { echo "沒有 pyenv-virtualenv 外掛，停"; exit 1; }
NVCC=/usr/local/cuda-12.6/bin/nvcc; [ -x "$NVCC" ] || { echo "沒有 $NVCC，停"; exit 1; }; "$NVCC" --version | tail -1
for p in "$PYENV_ROOT/versions/grounded_sam" "$PYENV_ROOT/versions/webots_visual_hull" "$HOME/.venvs/mvsa" "$HOME/webots_program" "$HOME/mvsanywhere"; do
  [ -e "$p" ] && { echo "已存在 $p，停（不覆蓋）"; exit 1; }; done
echo "-- code.tar 會蓋掉的既有檔（內容與本機不同）："
n=0; while read -r h f; do if [ -e "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" != "$h" ]; then echo "   $f"; n=$((n+1)); fi; done < "$D/code_sha256.txt"; echo "   共 $n 個"
read -p "確認後按 Enter 開始安裝（Ctrl-C 取消）…"
echo "== 1 Python"; pyenv install -s 3.8.10; pyenv install -s 3.10.10
echo "== 2 grounded_sam"; pyenv virtualenv 3.8.10 grounded_sam
G="$PYENV_ROOT/versions/grounded_sam/bin/python"; "$G" -m pip install -q --upgrade pip
"$G" -m pip install --no-deps -r "$D/req_grounded_sam.txt" --extra-index-url https://download.pytorch.org/whl/cu121
echo "== 2 webots_visual_hull"; pyenv virtualenv 3.10.10 webots_visual_hull
W="$PYENV_ROOT/versions/webots_visual_hull/bin/python"; "$W" -m pip install -q --upgrade pip
"$W" -m pip install --no-deps -r "$D/req_webots_visual_hull.txt" --extra-index-url https://download.pytorch.org/whl/cu124
echo "== 3 mvsa"; mkdir -p "$HOME/.venvs"; "$W" -m venv "$HOME/.venvs/mvsa"
echo "$PYENV_ROOT/versions/webots_visual_hull/lib/python3.10/site-packages" > "$HOME/.venvs/mvsa/lib/python3.10/site-packages/zz_webots_visual_hull.pth"   # 同本機檔名與內容
"$HOME/.venvs/mvsa/bin/python" -m pip install --no-deps -r "$D/req_mvsa_extra.txt"
echo "== 4 程式"; tar -xf "$D/code.tar" -C /; (cd / && sha256sum -c --quiet "$D/code_sha256.txt") && echo "code sha256 全部一致"
echo "== 5 試 import"
"$G" -c "import torch;print('grounded_sam torch',torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
CUDACXX="$NVCC" PATH="/usr/local/cuda-12.6/bin:$PATH" "$W" -c "import torch,torchhull;print('webots_visual_hull torch',torch.__version__,torch.cuda.is_available(),'torchhull ok')"
"$HOME/.venvs/mvsa/bin/python" -c "import torch,kornia,lightning;print('mvsa torch',torch.__version__,torch.cuda.is_available())"
echo "== 完成；log：$LOG"
