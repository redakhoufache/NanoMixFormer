#!/usr/bin/env bash
# One-off environment setup. Run once per machine, then use run_train.sh or the Python API,
# which use the active environment.
#
#     ./setup_env.sh
#
# On Grid5000, system packages need sudo-g5k; elsewhere plain sudo.
set -euo pipefail

CUDA_INDEX="${CUDA_INDEX:-https://download.pytorch.org/whl/cu121}"
TORCH_VERSION="${TORCH_VERSION:-2.1.0}"

if command -v sudo-g5k >/dev/null 2>&1; then SUDO=sudo-g5k
elif command -v sudo >/dev/null 2>&1; then SUDO=sudo
else SUDO=""; fi

# blast+: consensus identification; mafft: species consensus
echo "Installing system tools"
if [ -n "$SUDO" ]; then
    $SUDO apt-get update -qq
    $SUDO apt-get install -y --no-install-recommends \
        python3-dev build-essential ncbi-blast+ mafft
else
    echo "  no sudo available: assuming the tools are already installed"
fi


python -m pip install --upgrade pip wheel --quiet
python -m pip install "torch==${TORCH_VERSION}" --index-url "$CUDA_INDEX"
python -m pip install -r requirements.txt

echo "Verification"
for tool in blastn makeblastdb mafft badread; do
    printf "  %-14s %s\n" "$tool" "$(command -v "$tool" || echo MISSING)"
done
python - <<'PY'
import importlib, sys
print(f"  {'python':<14} {sys.version.split()[0]}")
for mod in ("torch", "numpy", "pandas", "sklearn", "yaml", "matplotlib", "Levenshtein"):
    try:
        print(f"  {mod:<14} {getattr(importlib.import_module(mod), '__version__', 'ok')}")
    except ImportError:
        print(f"  {mod:<14} MISSING")
import torch
print(f"  {'cuda':<14} {torch.cuda.is_available()}")
PY
