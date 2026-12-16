#!/usr/bin/env bash
# real_r7_p1_install_v6.sh — ＝v5，只換 requirements 來源為同目錄 p1v4/（SPEC_R7 §12，2026-12-15）。★ 新檔，v5 不動。
#   p1v4/req_grounded_sam.txt＝p1v3 去掉 chumpy==0.70：3090 v5 停在 chumpy sdist 建置（setup.py import pip 失敗）；本機乾淨 venv 有／無 build isolation 都建不起來；
#   本機 grounded_sam 的 chumpy 本身 import 就失敗（numpy 無 bool）；實機 w_sam strace 只開過 chumpy egg 目錄（sys.path 掃描），未載入其 .py。
# real_r7_p1_install_v5.sh — ＝v4，只換 requirements 來源為同目錄 p1v3/req_*.txt（SPEC_R7 §11，2026-12-15）。★ 新檔，v4 不動。
#   原因（3090 實測）：v4 在 grounded_sam pip 停於 `No matching distribution found for ackermann-msgs==2.0.2`。
#   舊 req 由 pip freeze 產生時帶了 PYTHONPATH（ROS Jazzy／webots_ws），混入 177 個 ROS 套件；p1v3 改以 `env -u PYTHONPATH pip freeze` 的套件名篩選，
#   留 170／139／12 行，版本與舊 req 逐行相同（0 差），被去掉的列在 req_*.txt.dropped。workers strace 未載入任何 ROS 路徑 .py。
# real_r7_p1_install_v4.sh — ＝v3，改三處（SPEC_R7 §10，2026-12-15）。★ 新檔，v3 不動。
#   1 拿掉 nvcc 前檢與 torchhull 試 import：r6b_real_s3_strace 四個 strace（open/openat，-f）torchhull 只出現 dist-info 掃描，
#     torchhull/__init__.py、charonload/、nvcc、/usr/local/cuda 皆 0 次 → 實機流程不 import torchhull，不需 CUDA toolkit。
#     torchhull 仍照 req 裝（套件版本與本機一致）；之後若要用，3090 需另裝 CUDA 8 套件（§10）。
#   2 pip 一律 --no-cache-dir（3090 /home 剩 30 GB）。
#   3 前檢 /home 可用 ≥ 18 GB。
# real_r7_p1_install_v3.sh — ＝v2，但 mvsanywhere_hero.ckpt 若 ~/r7_p1/code.tar（先前已傳的 v1 包）在，就從裡面取出，不再下載 2.4 GB（使用者「前面的已經傳完了」）。★ 新檔（2026-12-15）。v2 不動。
# 原說明：real_r7_p1_install_v2.sh — SPEC_R7 §9：3090 建感知環境（＝v1 去掉解 tar；程式改由 GitHub）。
# 前提（install 前由使用者執行，見 SPEC_R7 §9.4）：/home/cho/webots_program＝GitHub srp-merge-classifier、其下 MobileSAM＝fork f706ad9；
#   /home/cho/webots_program_arm＝real-robot 分支（本檔所在）。
# 步驟（任一步失敗就停；目標環境已存在就停，不覆蓋）：
#   0 前檢：主機名、pyenv-virtualenv、/home 可用 ≥18 GB、三個環境與 ~/mvsanywhere 不存在、~/webots_program 存在
#   1 pyenv install 3.8.10、3.10.10（-s：已裝就跳過）
#   2 grounded_sam（3.8.10）、webots_visual_hull（3.10.10）：pip install --no-deps -r 釘版本（torch 官方 cu121／cu124 索引）
#   3 ~/.venvs/mvsa＝webots_visual_hull 的 python -m venv＋zz_webots_visual_hull.pth（同本機）＋req_mvsa_extra
#   4 mvsanywhere：git clone 官方 repo、checkout 5bd49bb（本機版本）、下載 mvsanywhere_hero.ckpt（官方 README:62 網址）
#   5 試 import：torch.cuda（兩版）、open_clip＋trimesh、mvsa（不 import torchhull）
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; LOG="$HOME/r7_p1_install_v6_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1
echo "== 0 前檢"; hostname; [ "$(hostname)" = "neaf-3090" ] || { echo "不是 neaf-3090，停"; exit 1; }
export PYENV_ROOT="$HOME/.pyenv"; export PATH="$PYENV_ROOT/bin:$PATH"; eval "$(pyenv init -)"
pyenv virtualenv --version >/dev/null 2>&1 || { echo "沒有 pyenv-virtualenv 外掛，停"; exit 1; }
AV=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc 0-9); echo "/home 可用 ${AV} GB"; [ "$AV" -ge 18 ] || { echo "/home 可用不足 18 GB，停"; exit 1; }
for p in "$PYENV_ROOT/versions/grounded_sam" "$PYENV_ROOT/versions/webots_visual_hull" "$HOME/.venvs/mvsa" "$HOME/mvsanywhere"; do
  [ -e "$p" ] && { echo "已存在 $p，停（不覆蓋）"; exit 1; }; done
[ -d "$HOME/webots_program/srp" ] && [ -d "$HOME/webots_program/MobileSAM/MobileSAMv2" ] || { echo "缺 ~/webots_program（srp、MobileSAM），先照 SPEC_R7 §9.4 clone，停"; exit 1; }
read -p "前檢通過，按 Enter 開始安裝（Ctrl-C 取消）…"
echo "== 1 Python"; pyenv install -s 3.8.10; pyenv install -s 3.10.10
echo "== 2 grounded_sam"; pyenv virtualenv 3.8.10 grounded_sam
G="$PYENV_ROOT/versions/grounded_sam/bin/python"; "$G" -m pip install --no-cache-dir -q --upgrade pip
"$G" -m pip install --no-cache-dir --no-deps -r "$D/req_grounded_sam.txt" --extra-index-url https://download.pytorch.org/whl/cu121
echo "== 2 webots_visual_hull"; pyenv virtualenv 3.10.10 webots_visual_hull
W="$PYENV_ROOT/versions/webots_visual_hull/bin/python"; "$W" -m pip install --no-cache-dir -q --upgrade pip
"$W" -m pip install --no-cache-dir --no-deps -r "$D/req_webots_visual_hull.txt" --extra-index-url https://download.pytorch.org/whl/cu124
echo "== 3 mvsa"; mkdir -p "$HOME/.venvs"; "$W" -m venv "$HOME/.venvs/mvsa"
echo "$PYENV_ROOT/versions/webots_visual_hull/lib/python3.10/site-packages" > "$HOME/.venvs/mvsa/lib/python3.10/site-packages/zz_webots_visual_hull.pth"
"$HOME/.venvs/mvsa/bin/python" -m pip install --no-cache-dir --no-deps -r "$D/req_mvsa_extra.txt"
echo "== 4 mvsanywhere"; git clone https://github.com/nianticlabs/mvsanywhere.git "$HOME/mvsanywhere"; git -C "$HOME/mvsanywhere" checkout 5bd49bb
mkdir -p "$HOME/mvsanywhere/weights"
if [ -f "$HOME/r7_p1/code.tar" ]; then tar -xkf "$HOME/r7_p1/code.tar" -C / home/cho/mvsanywhere/weights/mvsanywhere_hero.ckpt; echo "ckpt 取自 ~/r7_p1/code.tar"
else curl -fL -o "$HOME/mvsanywhere/weights/mvsanywhere_hero.ckpt" https://storage.googleapis.com/niantic-lon-static/research/mvsanywhere/mvsanywhere_hero.ckpt; fi
[ "$(sha256sum "$HOME/mvsanywhere/weights/mvsanywhere_hero.ckpt" | cut -c1-16)" = "00878bab903b1d38" ] || { echo "mvsanywhere_hero.ckpt sha256 與本機不同，停"; exit 1; }; echo "ckpt sha256 一致"
echo "== 5 試 import"
"$G" -c "import torch;print('grounded_sam torch',torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
"$W" -c "import torch,open_clip,trimesh;print('webots_visual_hull torch',torch.__version__,torch.cuda.is_available())"
"$HOME/.venvs/mvsa/bin/python" -c "import torch,kornia,lightning;print('mvsa torch',torch.__version__,torch.cuda.is_available())"
echo "== 完成；log：$LOG"
