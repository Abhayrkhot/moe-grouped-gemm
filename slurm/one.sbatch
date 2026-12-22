#!/usr/bin/env bash
#SBATCH --job-name=mgg-one
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100@80g
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/mgg/logs/%x-%j.out
# Run one benchmark module on an A100-80GB (build first):  sbatch slurm/one.sbatch moe --dtype fp16 --out results/moe.csv
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python setup.py build_ext --inplace > /dev/null
MOD=$1; shift
python -m bench.$MOD "$@"
