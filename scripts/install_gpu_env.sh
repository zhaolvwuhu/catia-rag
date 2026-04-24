#!/usr/bin/env bash
# GPU PyTorch (CUDA 12.4 wheels) + editable catia-rag. Requires NVIDIA driver (e.g. 550+).
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate
pip install --upgrade pip
export TMPDIR="${TMPDIR:-$(pwd)/.pip-tmp}"
mkdir -p "$TMPDIR"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -e .
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible to PyTorch'; print('OK', torch.__version__, torch.cuda.get_device_name(0))"
echo "Done. Activate: source .venv/bin/activate"
