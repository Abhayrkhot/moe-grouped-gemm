#!/usr/bin/env bash
#SBATCH --job-name=mgg-bench
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100@80g
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/%u/mgg/logs/%x-%j.out
# Tests, then a benchmark module, on one A100-80GB:  sbatch slurm/bench.sbatch gemm [module args]
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem --format=csv
python setup.py build_ext --inplace > /dev/null
python -m pytest -q -p no:cacheprovider
MOD=${1:-gemm}; shift || true
python -m bench.$MOD "$@"
