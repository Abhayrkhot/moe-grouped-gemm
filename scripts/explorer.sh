#!/usr/bin/env bash
# Sync the tree to an HPC scratch directory (one tar-over-ssh connection; shared login nodes are often
# overloaded) and run a command there. Example: scripts/explorer.sh 'sbatch slurm/build.sbatch'
# Settings come from scripts/local.env (not tracked): MGG_SSH_KEY, MGG_HPC_HOST, MGG_HPC_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f scripts/local.env ] && source scripts/local.env
: "${MGG_HPC_HOST:?set MGG_HPC_HOST in scripts/local.env}" "${MGG_HPC_DIR:?set MGG_HPC_DIR in scripts/local.env}"
SSH=(ssh -o BatchMode=yes)
[ -n "${MGG_SSH_KEY:-}" ] && SSH+=(-i "$MGG_SSH_KEY")
LOGS=$(dirname "$MGG_HPC_DIR")/logs
tar czf - --exclude=.git --exclude='*.so' --exclude=build --exclude=__pycache__ --exclude=results/build.log . \
  | "${SSH[@]}" "$MGG_HPC_HOST" "mkdir -p $MGG_HPC_DIR $LOGS && tar xzf - -C $MGG_HPC_DIR 2>/dev/null; cd $MGG_HPC_DIR && ${*:-true}"
