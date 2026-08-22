#!/usr/bin/env bash
# Create the project environment. Prefers uv (fast, no root); falls back to conda.
# Run AFTER `module load cuda/<version>`.
#   bash env/setup.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

: "${VOICERAG_ROOT:=${SCRATCH:-$HOME}/voicerag}"
echo "==> repo root : $REPO_ROOT"
echo "==> data root : $VOICERAG_ROOT"
mkdir -p "$VOICERAG_ROOT"/{hf_cache,data,index,ckpt,results,logs} logs

# --- keep every cache OFF $HOME (quota killer) -------------------------------
cat > "$REPO_ROOT/env/env.sh" <<EOF
# source this before any work:  source env/env.sh
export VOICERAG_ROOT="$VOICERAG_ROOT"
export HF_HOME="\$VOICERAG_ROOT/hf_cache"
export HF_DATASETS_CACHE="\$VOICERAG_ROOT/hf_cache/datasets"
export TRANSFORMERS_CACHE="\$VOICERAG_ROOT/hf_cache/transformers"
export TORCH_HOME="\$VOICERAG_ROOT/hf_cache/torch"
export XDG_CACHE_HOME="\$VOICERAG_ROOT/hf_cache/xdg"
export TRITON_CACHE_DIR="\$VOICERAG_ROOT/hf_cache/triton"
export PIP_CACHE_DIR="\$VOICERAG_ROOT/hf_cache/pip"
export UV_CACHE_DIR="\$VOICERAG_ROOT/hf_cache/uv"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export HF_HUB_ENABLE_HF_TRANSFER=1
[ -f "$REPO_ROOT/.venv/bin/activate" ] && source "$REPO_ROOT/.venv/bin/activate"
EOF
# shellcheck source=/dev/null
source "$REPO_ROOT/env/env.sh"
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$TRITON_CACHE_DIR"

# --- python env ---------------------------------------------------------------
if command -v uv >/dev/null 2>&1; then
  echo "==> using uv"
else
  echo "==> installing uv to ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.11 .venv
  source .venv/bin/activate
  # Torch first, matched to the cluster's CUDA. cu124 works with driver >= 550.
  uv pip install --index-url https://download.pytorch.org/whl/cu124 torch
  uv pip install -r env/requirements.txt
else
  echo "==> uv unavailable, falling back to conda"
  conda create -y -p "$REPO_ROOT/.venv" python=3.11
  conda run -p "$REPO_ROOT/.venv" pip install torch --index-url https://download.pytorch.org/whl/cu124
  conda run -p "$REPO_ROOT/.venv" pip install -r env/requirements.txt
  source activate "$REPO_ROOT/.venv" 2>/dev/null || conda activate "$REPO_ROOT/.venv"
fi

echo
echo "==> verifying"
python - <<'PY'
import sys
print(f"  python {sys.version.split()[0]}")
try:
    import torch
    print(f"  torch  {torch.__version__}  cuda={torch.cuda.is_available()}  devices={torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"    [{i}] {p.name}  {p.total_memory/2**30:.0f} GiB  sm_{p.major}{p.minor}")
except Exception as e:
    print(f"  torch  FAILED: {e}")
for m in ("polars", "pyarrow", "transformers", "datasets", "huggingface_hub"):
    try:
        mod = __import__(m); print(f"  {m:16s} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  {m:16s} MISSING ({e})")
PY

cat <<EOF

==> done.

  Every session:   source env/env.sh
  GPU count 0 here is EXPECTED on a login node.
  Next:            python scripts/01_download.py --root \$VOICERAG_ROOT
EOF
