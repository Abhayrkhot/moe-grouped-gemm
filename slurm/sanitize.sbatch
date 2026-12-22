#!/usr/bin/env bash
#SBATCH --job-name=mgg-sanitize
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/mgg/logs/%x-%j.out
# compute-sanitizer over the correctness suite: memcheck (out-of-bounds / misaligned access), racecheck
# (shared-memory hazards), synccheck (barrier misuse), initcheck (reads of uninitialized global memory).
#   sbatch slurm/sanitize.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python setup.py build_ext --inplace > /dev/null
rc=0
for tool in memcheck racecheck synccheck initcheck; do
  echo "=== compute-sanitizer --tool $tool"
  # CUDA graph capture is not supported under the sanitizer, so that one test is excluded.
  compute-sanitizer --tool $tool --error-exitcode 9 --launch-timeout 0 \
    python -m pytest -q -x -p no:cacheprovider -k "not graph_capturable" 2>&1 | tail -25
  s=${PIPESTATUS[0]}
  echo "=== $tool exit status $s"
  [ "$s" -ne 0 ] && rc=1
done
exit $rc
