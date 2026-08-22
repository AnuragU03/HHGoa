#!/bin/bash
#SBATCH --job-name=PLACEHOLDER
#SBATCH --partition=gpu              # <-- from preflight section 1
#SBATCH --gres=gpu:h200:8            # <-- from preflight section 1
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
