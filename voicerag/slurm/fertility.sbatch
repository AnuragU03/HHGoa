#!/bin/bash
#SBATCH --job-name=fertility
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# CPU-only job (tokenizers). No --gres needed; don't waste a GPU allocation.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/env.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}   # models pre-downloaded on the login node
echo "node=$(hostname) start=$(date -Is)"
python src/fertility.py --root "$VOICERAG_ROOT" --model BAAI/bge-m3 --n-per-lang 2000
echo "end=$(date -Is)"
