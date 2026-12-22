#!/usr/bin/env bash
#SBATCH --job-name=mgg-test
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/mgg/logs/%x-%j.out
# Correctness tests on one A100 (build first): sbatch slurm/test.sbatch [pytest args]
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
python setup.py build_ext --inplace > /dev/null
python -m pytest -q -rfE -p no:cacheprovider "$@"
