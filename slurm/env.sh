# Sourced by the job scripts: modules, the scratch Python env, build settings.
module load python/3.13.5 cuda/12.8.0
[ -f "$SLURM_SUBMIT_DIR/slurm/local.sh" ] && source "$SLURM_SUBMIT_DIR/slurm/local.sh"   # site overrides (not tracked)
export MGG_ENV=${MGG_ENV:-/scratch/$USER/mgg/venv}   # Python env with torch (CUDA 12.8 build)
export PYTHONNOUSERSITE=1                      # ~/.local has an old torch that would shadow the venv's
source "$MGG_ENV/bin/activate"
export TORCH_CUDA_ARCH_LIST="8.0+PTX"          # A100 (sm_80); PTX lets newer GPUs JIT it
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-8}
export TMPDIR=/scratch/$USER/mgg/tmp && mkdir -p "$TMPDIR"
export no_proxy=localhost,127.0.0.1
export CUDA_CACHE_PATH=/scratch/$USER/mgg/nv-cache
