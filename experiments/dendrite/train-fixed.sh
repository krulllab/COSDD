#!/bin/bash --login
#SBATCH -J dendrite-fixed
#SBATCH -o logs/%x-%j.out   # stdout and stderr, relative to the submission directory (the repo root)
#SBATCH -n 1      # Required (parallel jobs)  - defaults to 1 for serial
#SBATCH -c 8      # CPUs for DataLoader workers
#SBATCH --mem=32G
#SBATCH --partition=dgx
#SBATCH --gres=gpu:18gb:1
#SBATCH --time=24:00:00

# Trains the signal decoder and direct denoiser on the fixed VAE of dendrite/discrete/logistic/.
# Submit from the repo root, naming the signal decoder variant: mse, table or predicted
#   for v in mse table predicted; do sbatch experiments/dendrite/train-fixed.sh $v; done
set -euo pipefail
variant=${1:?"name a variant: mse, table or predicted"}
uv run cosdd-train experiments/dendrite/train-fixed-$variant.yaml
