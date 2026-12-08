#!/usr/bin/env bash
# Set up Ubuntu 24.04 on WSL2 for the assistant: ROCm (WSL usecase) + PyTorch ROCm + this package.
#
# ROCm-on-WSL package names and wheel URLs change between releases. Check them against
# AMD's "Install Radeon software for WSL with ROCm" guide for your version before running:
#   https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/
# Override the defaults with env vars, e.g.
#   AMDGPU_INSTALL_DEB_URL=... TORCH_INDEX_URL=... ./scripts/setup_wsl_rocm.sh
set -euo pipefail

: "${AMDGPU_INSTALL_DEB_URL:?Set AMDGPU_INSTALL_DEB_URL to the amdgpu-install .deb for ROCm 7.2.1 (noble) from repo.radeon.com}"
: "${TORCH_INDEX_URL:=https://download.pytorch.org/whl/rocm7.2}"   # or AMD's repo.radeon.com wheels for WSL

echo "==> Installing ROCm (WSL usecase, no kernel driver — Windows provides it via /dev/dxg)"
sudo apt-get update
sudo apt-get install -y wget python3-venv python3-pip
wget -O /tmp/amdgpu-install.deb "$AMDGPU_INSTALL_DEB_URL"
sudo apt-get install -y /tmp/amdgpu-install.deb
sudo amdgpu-install -y --usecase=wsl,rocm --no-dkms

echo "==> Checking the GPU is visible"
ls -l /dev/dxg || { echo "/dev/dxg missing: update the Windows AMD driver and WSL (wsl --update)"; exit 1; }
rocminfo | grep -E "Marketing Name|gfx" || echo "warning: rocminfo did not list a GPU agent"

echo "==> Python environment"
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url "$TORCH_INDEX_URL"
# PyTorch wheels bundle their own HSA runtime; on WSL it must be the system one (ROCDXG-aware).
TORCH_LIB=$(python -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
rm -f "$TORCH_LIB"/libhsa-runtime64.so* || true
pip install -e ".[jupyter,dev]"

python - <<'PY'
from jupyter_ai_assistant.gpu import describe
print(describe())
PY
echo "==> Done. Start Lemonade Server, then: jupyter lab notebooks/demo.ipynb"
