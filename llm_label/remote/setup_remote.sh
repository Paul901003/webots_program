#!/bin/bash
# setup_remote.sh — 第 2 批：在遠端 $LLM_HOST 架 LLaVA 服務（使用者 2026-11-10 要自己執行）。在「本機」執行：
#   bash /home/cho/webots_program_arm/llm_label/remote/setup_remote.sh
# 遠端只寫 ~/llava_srv/ 與 ~/.cache/huggingface/hub/models--llava-hf--llama3-llava-next-8b-hf；不用 sudo。
# torch：RTX 5090（sm_120）需 cu128 版，故用 torch 2.7.1+cu128（本機 2.6.0+cu124）；其餘套件版本同本機 llava env。
# 實際架設（2026-11-10）：使用者逐步手動執行等效指令；模型改在遠端 hf download（snapshot b041c0d0…，權重 blob 雜湊與本機相同）；
# AutoProcessor 需 Pillow（image processor），補裝 pillow==12.3.0（同本機）；未裝 torchvision（本機 0.21.0+cu124 對應 torch 2.6）。
set -euo pipefail
R="${LLM_HOST:?需用指令傳入 LLM_HOST（如 cho@<IP>）}"
HERE="$(cd "$(dirname "$0")" && pwd)"
M=models--llava-hf--llama3-llava-next-8b-hf

echo "== 1. 建 venv"
ssh $R 'mkdir -p ~/llava_srv && python3 -m venv ~/llava_srv/venv && ~/llava_srv/venv/bin/pip install -q --upgrade pip'

echo "== 2. 裝套件（torch 約 3 GB，需數分鐘）"
ssh $R '~/llava_srv/venv/bin/pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 &&
        ~/llava_srv/venv/bin/pip install -q transformers==5.17.0 bitsandbytes==0.50.2 accelerate==1.15.0 tokenizers==0.23.2 \
            safetensors==0.8.0 huggingface_hub==1.33.0 numpy==2.2.6 pillow==12.3.0'

echo "== 3. 複製模型（16 GB，snapshot b041c0d0…）"
ssh $R "mkdir -p ~/.cache/huggingface/hub"
if ssh $R 'which rsync >/dev/null'; then
  rsync -a --info=progress2 ~/.cache/huggingface/hub/$M $R:.cache/huggingface/hub/
else
  scp -r ~/.cache/huggingface/hub/$M $R:.cache/huggingface/hub/
fi

echo "== 4. 複製服務程式"
scp "$HERE/llava_server.py" "$HERE/serve.sh" $R:llava_srv/
ssh $R 'chmod +x ~/llava_srv/serve.sh ~/llava_srv/llava_server.py'

echo "== 5. 檢查（不寫入）"
ssh $R '~/llava_srv/venv/bin/python3 -c "
import torch,transformers,bitsandbytes as b
print(\"versions\",torch.__version__,transformers.__version__,b.__version__)
print(\"gpu\",torch.cuda.get_device_name(0),\"capability\",torch.cuda.get_device_capability(0))
x=torch.randn(512,512,device=\"cuda\"); print(\"matmul ok\",float((x@x).sum())==float((x@x).sum()))
"'
ssh $R 'du -sh ~/.cache/huggingface/hub/'$M'; ls ~/.cache/huggingface/hub/'$M'/snapshots/'
echo "== 第 2 批完成"
