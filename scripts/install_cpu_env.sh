#!/usr/bin/env bash
# Install catia-rag with CPU-only PyTorch (much smaller than CUDA wheels; avoids disk blow-up).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
# shellcheck source=/dev/null
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
echo "Done. Activate: source .venv/bin/activate"
