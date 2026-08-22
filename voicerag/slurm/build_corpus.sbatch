#!/bin/bash
#SBATCH --job-name=build_corpus
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Memory-heavy, CPU-only. 55.6 GB of parquet -> exploded passages.
# If you OOM, add --limit-files to shard the run.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/env.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
echo "node=$(hostname) start=$(date -Is)"
python scripts/02_inspect_schema.py --root "$VOICERAG_ROOT"
python src/pseudo_docs.py --root "$VOICERAG_ROOT" --strategy url --target-words 3000
echo "end=$(date -Is)"
