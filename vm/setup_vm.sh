#!/usr/bin/env bash
# One-time VM setup (safe to run again). Checks the GPU stack and stops on any failure;
# it does not try to repair drivers or the system.
#   bash vm/setup_vm.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$HOME/envs/doccgen}"
CU128="https://download.pytorch.org/whl/cu128"
fail() { echo "SETUP FAILED: $*" >&2; exit 1; }

for tool in curl git tmux unzip gcloud; do
    command -v "$tool" > /dev/null || fail "'$tool' is not installed"
done
command -v nvidia-smi > /dev/null || fail "nvidia-smi not found: the NVIDIA driver is not installed"
nvidia-smi || fail "nvidia-smi cannot talk to the GPU driver"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
command -v uv > /dev/null || fail "uv was not installed"

# uv brings its own Python 3.11; the system Python is not touched.
if [ ! -x "$VENV/bin/python" ]; then
    uv venv --python 3.11 "$VENV"
fi
PY="$VENV/bin/python"
"$PY" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' || fail "$VENV is not a Python 3.11 environment"

uv pip install --python "$PY" torch==2.11.0 --index-url "$CU128"
uv pip install --python "$PY" -r "$ROOT/requirements-gpu.txt" \
    --extra-index-url "$CU128" --index-strategy unsafe-best-match

"$PY" - <<'CHECK' || fail "GPU checks did not pass (message above)"
import sys
import torch

print("torch", torch.__version__)
if torch.__version__ != "2.11.0+cu128":
    sys.exit("torch is not the pinned 2.11.0+cu128 build")
if not torch.cuda.is_available():
    sys.exit("torch.cuda.is_available() is False")
print("GPU:", torch.cuda.get_device_name(0))
import bitsandbytes as bnb

layer = bnb.nn.Linear4bit(64, 64, quant_type="nf4", compute_dtype=torch.float16).cuda()
out = layer(torch.ones(1, 64, dtype=torch.float16, device="cuda"))
if layer.weight.__class__.__name__ != "Params4bit" or not torch.isfinite(out).all():
    sys.exit("bitsandbytes did not run a 4-bit layer on the GPU")
print("bitsandbytes", bnb.__version__, "4-bit layer OK")
CHECK

lock="$ROOT/vm/env_lock_$(date -u +%Y%m%d).txt"
uv pip freeze --python "$PY" > "$lock"
echo "setup OK. Package list: $lock"
