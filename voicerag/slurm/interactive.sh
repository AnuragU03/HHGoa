#!/bin/bash
# Grab an interactive 8xH200 node for development.
#   bash slurm/interactive.sh [hours]
HOURS="${1:-4}"
exec salloc \
  --partition=gpu \
  --gres=gpu:h200:8 \
  --cpus-per-task=64 \
  --mem=512G \
  --time="${HOURS}:00:00" \
  srun --pty bash -l
