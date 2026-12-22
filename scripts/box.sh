#!/usr/bin/env bash
# Correctness loop on the dev box (RTX 3050 Ti, sm_86): sync the tree, build and run a command in the
# CUDA 12.8 dev image. sm_86 runs the same mma.sync/cp.async/ldmatrix as the A100, so this checks kernel
# logic in seconds; performance numbers come only from A100 runs (slurm/).
#   scripts/box.sh                 build + full test suite
#   scripts/box.sh pytest -k swiglu -x
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f scripts/local.env ] && source scripts/local.env
BOX=${MGG_BOX:-box}
REMOTE=Projects/moe-grouped-gemm
tar czf - --exclude=.git --exclude='*.so' --exclude=build --exclude=__pycache__ --exclude=results . \
  | ssh "$BOX" "mkdir -p $REMOTE && tar xzf - -C $REMOTE"
CMD=${*:-pytest tests -q -x}
ssh "$BOX" "cd $REMOTE && docker run --rm --gpus all -e TORCH_CUDA_ARCH_LIST=8.6 -e MAX_JOBS=10 \
  -v \$PWD:/work -v mgg-cache:/root/.cache mggdev:cu128 bash -c \
  'python setup.py build_ext --inplace 2>&1 | grep -E \"error|Error|warning: .*spill|registers|spill\" | sort | uniq -c | sort -rn | head -30; $CMD'"
