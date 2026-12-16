#!/usr/bin/env bash
# real_r7_p1_install_gs_v7.sh — 只重建 grounded_sam（SPEC_R7 §13，2026-12-15）。★ 新檔，v6 不動。
#   原因：v6（20:24–21:12）已全部裝完；我 21:45 給的指令先 `pyenv uninstall -f grounded_sam` 把裝好的 grounded_sam 刪了，v6 重跑又因 webots_visual_hull 已存在而停。
#   本檔＝v6 的步驟 2 grounded_sam 段＋該 env 試 import；其餘（webots_visual_hull、mvsa、mvsanywhere）只檢查存在、不動。
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; LOG="$HOME/r7_p1_install_gs_v7_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1
echo "== 0 前檢"; hostname; [ "$(hostname)" = "neaf-3090" ] || { echo "不是 neaf-3090，停"; exit 1; }
export PYENV_ROOT="$HOME/.pyenv"; export PATH="$PYENV_ROOT/bin:$PATH"; eval "$(pyenv init -)"
pyenv virtualenv --version >/dev/null 2>&1 || { echo "沒有 pyenv-virtualenv 外掛，停"; exit 1; }
[ -x "$PYENV_ROOT/versions/3.8.10/bin/python" ] || { echo "沒有 pyenv 3.8.10，停"; exit 1; }
[ -e "$PYENV_ROOT/versions/grounded_sam" ] && { echo "已存在 grounded_sam，停（不覆蓋）"; exit 1; }
for p in "$PYENV_ROOT/versions/webots_visual_hull" "$HOME/.venvs/mvsa" "$HOME/mvsanywhere"; do [ -e "$p" ] || { echo "缺 $p，停"; exit 1; }; done
AV=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc 0-9); echo "/home 可用 ${AV} GB"; [ "$AV" -ge 8 ] || { echo "/home 可用不足 8 GB，停"; exit 1; }
echo "req sha256 $(sha256sum "$D/req_grounded_sam.txt" | cut -c1-16)（應為 66095db16352780e）"
echo "== 2 grounded_sam"; pyenv virtualenv 3.8.10 grounded_sam
G="$PYENV_ROOT/versions/grounded_sam/bin/python"; "$G" -m pip install --no-cache-dir -q --upgrade pip
"$G" -m pip install --no-cache-dir --no-deps -r "$D/req_grounded_sam.txt" --extra-index-url https://download.pytorch.org/whl/cu121
echo "== 5 試 import"
"$G" -c "import torch;print('grounded_sam torch',torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
echo "== 完成；log：$LOG"
