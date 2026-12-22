#!/usr/bin/env bash
# Sync the tree to Explorer scratch (one tar-over-ssh connection; the login node is often overloaded)
# and run a command there. Example: scripts/explorer.sh 'sbatch slurm/build.sbatch'
set -euo pipefail
cd "$(dirname "$0")/.."
KEY=${MGG_SSH_KEY:-$HOME/.ssh/khot.ab-20261117T235841Z}
HOST=khot.ab@login.explorer.northeastern.edu
DIR=/scratch/khot.ab/mgg/moe-grouped-gemm
tar czf - --exclude=.git --exclude='*.so' --exclude=build --exclude=__pycache__ --exclude=results/build.log . \
  | ssh -i "$KEY" -o BatchMode=yes "$HOST" "mkdir -p $DIR /scratch/khot.ab/mgg/logs && tar xzf - -C $DIR 2>/dev/null; cd $DIR && ${*:-true}"
