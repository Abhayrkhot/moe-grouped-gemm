# moe-grouped-gemm

Grouped GEMM kernels and a complete mixture-of-experts feed-forward block for NVIDIA Ampere GPUs
(FP16 / BF16 tensor cores, CUDA, PyTorch extension). Results are being measured; numbers will be
added here from `results/*.csv` once the benchmark suite has run on an A100.

See `slurm/` and `scripts/` for how builds, tests and benchmarks are run.
