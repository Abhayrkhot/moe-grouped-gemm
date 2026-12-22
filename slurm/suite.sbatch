#!/usr/bin/env bash
#SBATCH --job-name=mgg-suite
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100@80g
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/mgg/logs/%x-%j.out
# Tests, then every benchmark, on one A100-80GB (build first: slurm/build.sbatch). Results land in results/.
#   sbatch slurm/suite.sbatch [dtype]
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
DT=${1:-fp16}
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem --format=csv
python setup.py build_ext --inplace > /dev/null
python -m pytest -q -p no:cacheprovider --junitxml=results/tests.xml || echo "TESTS FAILED"
python -m bench.gemm --dtype $DT --out results/gemm.csv
python -m bench.moe --dtype $DT --out results/moe.csv
python -m bench.ablate --dtype $DT --out results/ablate.csv
python -m bench.train --dtype bf16 --out results/train.csv
