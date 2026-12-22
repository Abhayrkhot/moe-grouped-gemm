#!/usr/bin/env bash
#SBATCH --job-name=mgg-tune
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100@80g
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/mgg/logs/%x-%j.out
# Data for the static tile-configuration rule and the SwiGLU dispatch: every configuration on every shape
# class (no baselines), and plain vs fused SwiGLU at equal MMA work.  Build first.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python setup.py build_ext --inplace > /dev/null
python -m bench.swiglu_micro | tee results/swiglu_micro.txt
python -m bench.gemm --dtype fp16 --no-baselines --configs 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 \
  --tokens 128,512,2048,8192,32768 --skews 0,1.0 --out results/gemm_sweep2.csv
