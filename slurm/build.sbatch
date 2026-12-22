#!/usr/bin/env bash
#SBATCH --job-name=mgg-build
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/mgg/logs/%x-%j.out
# Compile the extension on a CPU node (nvcc needs no GPU): sbatch slurm/build.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
mkdir -p results
python setup.py build_ext --inplace 2>&1 | tee results/build.log | grep -E "error|Error" || true
grep -E "registers|spill" results/build.log > results/ptxas.txt || true
echo "built: $(ls mgg/_C*.so)"
