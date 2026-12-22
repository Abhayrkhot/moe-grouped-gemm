#!/usr/bin/env bash
#SBATCH --job-name=mgg-test2gpu
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/%u/mgg/logs/%x-%j.out
# The multi-device test (kernel attributes are set per device): needs two GPUs.  sbatch slurm/test_multigpu.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
nvidia-smi -L
python setup.py build_ext --inplace > /dev/null
python -m pytest -q -p no:cacheprovider -k "every_device"
