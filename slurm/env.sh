# Sourced by the job scripts: modules, the scratch Python env, build settings.
module load python/3.13.5 cuda/12.8.0          # CUDA 12.8 matches the A100 nodes' 570 driver
export MGG_ENV=${MGG_ENV:-/scratch/$USER/ctk/venv}   # torch 2.11+cu128 env shared with the kernels lab
export PYTHONNOUSERSITE=1                      # ~/.local has an old torch that would shadow the venv's
source "$MGG_ENV/bin/activate"
export TORCH_CUDA_ARCH_LIST="8.0+PTX"          # A100 (sm_80); PTX lets newer GPUs JIT it
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-8}
export TMPDIR=/scratch/$USER/mgg/tmp && mkdir -p "$TMPDIR"
export no_proxy=localhost,127.0.0.1
export CUDA_CACHE_PATH=/scratch/$USER/mgg/nv-cache
