# moe-grouped-gemm

Grouped GEMM kernels and a complete, differentiable mixture-of-experts (MoE) feed-forward block for NVIDIA Ampere
GPUs: CUDA / C++ kernels (FP16 and BF16 tensor cores, FP32 accumulation) behind a PyTorch extension.

A MoE layer sends each token to a few of many experts, so every expert multiplies a different, routing-dependent number
of rows. The usual implementation loops over experts: hundreds of kernel launches, a host synchronization to read the
counts, and a GPU that sits mostly empty on small experts. `mgg` computes all experts in one launch whose size depends
only on shapes, never on the routing, so it never waits on the host and can be captured in a CUDA graph.

* **Grouped GEMM** with a device-built tile schedule, `cp.async` pipelining, swizzled shared memory and `mma.sync`.
* **Fusions** that remove whole kernels and memory round trips: token gather, row scatter, routing-weight scaling and a
  SwiGLU epilogue.
* **GPU routing**: a stable counting sort of the (token, expert) pairs, bit-identical to `torch.argsort(stable=True)`.
* **Training**: grouped weight-gradient kernel and an autograd block, checked against float64 autograd.
* **Integration**: `torch.library` custom ops (works with `torch.compile`), `nn.Module`, run-time autotuner.

All numbers below were measured on one **NVIDIA A100-SXM4-80GB** (Explorer cluster node, driver 570.86, CUDA 12.8,
PyTorch 2.11) in a single run, on an otherwise idle GPU, whose test suite passed (the final code: 236 passed, 1 skipped for needing
two GPUs). Raw data: [results/](results/); every table: [results/RESULTS.md](results/RESULTS.md); how each piece works:
[docs/DESIGN.md](docs/DESIGN.md).

## Results

### Grouped GEMM (60 cases: 5 open MoE models x 3 batch sizes x balanced / skewed routing x up and down projection)

* **Peak 243 TFLOP/s**, 78% of the A100's 312 TFLOP/s datasheet peak. Dense cuBLAS on the same total shapes reaches
  223 to 276 TFLOP/s here, so with 500 or more rows per expert the kernel runs at 75% to 103% of cuBLAS (median 90%).
* **1.0x to 2.9x** (median 1.28x) the speed of `cublasGemmGroupedBatchedEx`, the vendor grouped GEMM, and 0.9x to 3.4x
  (median 1.19x) the speed of `torch._grouped_mm`, which on this GPU performs the same as the per-expert loop and reads
  the offsets on the host (it cannot be captured in a CUDA graph).
* **Versus a loop of one cuBLAS GEMM per expert**: 1.17x to 6.16x (median 1.81x) when experts have fewer than 500 rows
  (22 cases; the Qwen3-30B-A3B down projection at 2,048 tokens gains 6.2x). When every expert has 512 or more rows a
  per-expert cuBLAS call is already a full GPU workload and slightly faster than this kernel: the loop wins in 12 of
  the 60 cases, at 0.87x to 1.00x of its speed, all of them Mixtral-8x7B and DeepSeek-V3 shapes.
* Against the roofline (the minimum of compute peak and HBM bandwidth for the bytes that must move) the kernel reaches
  49% to 78% over the 60 cases, median 70%; the small-batch cases are memory bound.

### MoE block, forward (routing + up/gate + SwiGLU + down + combine)

48 cases: 4 models, 1 to 8,192 tokens, balanced and skewed routing.

* **8 to 9 kernels** per forward, against 63 to 1,923 for the eager per-expert loop and 30 to 386 for a block built on
  `torch._grouped_mm` (including the routing ops around it). None of them synchronizes with the host.
* **1.0x to 35.6x** faster than the eager loop (median 13.9x) and **0.96x to 4.4x** the `torch._grouped_mm` block
  (median 2.4x). The large-batch Mixtral shapes are where all three are within a few percent of each other.
* Decode-size batches (16 and 64 tokens) replayed from a CUDA graph move 1.6 to 1.7 TB/s, 79% to 83% of the A100's HBM
  bandwidth. A single token takes 0.08 to 0.10 ms for the OLMoE, DeepSeek-V2-Lite and Qwen3-30B-A3B blocks.

### Training step (forward + backward, BF16)

**1.5x to 80x** faster than the eager loop under autograd, up to 193 TFLOP/s end to end.

### What each fusion is worth

Removing the fused row scatter makes the forward 1% to 26% slower (most at large batches). Removing the gather ranges
from 5% faster to 8% slower, so it matters at decode and mid sizes and is within noise at the largest batches. The
SwiGLU epilogue is a small win at decode sizes (1% to 3%) and costs up to 9% on large prefill batches, where the extra epilogue work is
not hidden, in exchange for never materializing the `[slots, 2I]` intermediate; `moe_forward(..., fuse_swiglu=False)`
trades that memory back for speed. Table in [results/RESULTS.md](results/RESULTS.md).

## Correctness

* Every result is compared with a **float64 reference** under one rule: at most twice the error PyTorch itself makes
  computing the same thing in the same dtype, plus a rounding floor. A test that feeds the checker wrong results confirms
  the rule is not vacuous.
* Covered: every tile configuration, FP16 and BF16, both weight layouts, shapes that fit no tile, experts with 0, 1,
  127, 129 and 300 rows, saturated SwiGLU gates, gradients against float64 autograd, the sorted layout against a stable
  argsort for up to 1,024 experts, `torch.compile` (aot_eager and inductor, bit-identical to eager), `torch.library.opcheck`,
  bit-for-bit repeatability of forward and weight gradients, and CUDA-graph capture and replay with changing routings.
* Out-of-contract inputs cannot fault: offsets outside the token range are clamped, expert ids are clamped, schedule
  mismatches trap instead of corrupting memory, and launch errors are raised. `mgg.set_debug(True)` validates index
  values (at the cost of a synchronization).
* `compute-sanitizer` (memcheck, racecheck, synccheck, initcheck) over the test suite: 0 errors, 0 hazards in all four tools
  ([slurm/sanitize.sbatch](slurm/sanitize.sbatch)). The first run of synccheck found a real defect in an experimental
  optimization (warps of one block taking different paths around a barrier); the optimization was removed.

## Install and use

Requires a CUDA 12.x toolchain, PyTorch with CUDA, and an Ampere or newer GPU.

```bash
pip install --no-build-isolation .          # builds the extension for the GPUs in TORCH_CUDA_ARCH_LIST
```

A complete MoE block, as a module:

```python
import torch
from mgg.nn import MoEBlock

block = MoEBlock(hidden=2048, intermediate=768, num_experts=128, topk=8, dtype=torch.bfloat16, device="cuda")
y, aux = block(x, return_aux_loss=True)     # x: [..., 2048]; differentiable; aux is the load-balance loss
```

The same block as functions, so you can bring your own router:

```python
from mgg import moe
y = moe.moe_forward(x, topk_ids, topk_weights, w_up, w_down)     # inference: fused SwiGLU epilogue
y = moe.moe(x, topk_ids, topk_weights, w_up, w_down)             # training: autograd to x, weights and both expert matrices
```

and the kernel underneath, for any per-expert matmul:

```python
import mgg
# rows offsets[g]:offsets[g+1] of `a` belong to expert g;  out[rows] = a[rows] @ w[g].T
out = mgg.grouped_gemm(a, w, offsets)                                     # w: [E, N, K]
out = mgg.grouped_gemm(x, w, offsets, a_rows=a_rows)                      # gather tokens in place
out = mgg.grouped_gemm(a, w, offsets, c_rows=c_rows, row_scale=weights)   # scatter rows, scale by routing weight
out = mgg.grouped_gemm(x, w_gate_up, offsets, a_rows=a_rows, epilogue="swiglu")
out = mgg.grouped_gemm(a, w, offsets, config="tune")                      # time every tile config once, cache the winner
dw = mgg.wgrad(dy, x, offsets, p_rows=a_rows)                             # per-expert weight gradient
```

`offsets` is an `int32` device tensor of cumulative row counts. Nothing in the call reads it on the host, so
the calls can be captured in a CUDA graph and replayed with different routings.

## Reproducing

```bash
scripts/box.sh pytest -q                    # build + tests in a CUDA container (any Ampere GPU)
sbatch slurm/build.sbatch                   # build on a CPU node (Slurm cluster with A100s)
sbatch slurm/suite.sbatch                   # tests, then every benchmark, on one A100-80GB -> results/*.csv
python -m bench.make_tables                 # results/RESULTS.md
sbatch slurm/sanitize.sbatch                # compute-sanitizer: memcheck, racecheck, synccheck, initcheck
```

Site settings (SSH key, host, scratch directory) go in `scripts/local.env` and `slurm/local.sh`, which are not tracked.

## Limits

Ampere or newer (`mma.sync`, `cp.async`); tested on A100 (sm_80) and RTX 3050 Ti (sm_86); Hopper runs these kernels but
not its `wgmma` path. FP16 and BF16 only. `K % 8 == 0` and `N % 8 == 0`. At most 1,024 experts. The values in `a_rows`
and `c_rows` are trusted unless debug mode is on. Details: [docs/DESIGN.md](docs/DESIGN.md).

## Layout

```
csrc/    kernels (grouped_gemm.cuh, wgrad.cuh, routing.cu, schedule.cu, elementwise.cu), bindings (ext.cpp)
mgg/     Python API: grouped_gemm, Schedule, autotune, wgrad, moe (functions + autograd), nn.MoEBlock, ops (custom ops)
tests/   correctness, gradients, routing, torch.compile
bench/   benchmarks and the table generator; results/ holds their CSVs
slurm/   build, test, benchmark, tuning and sanitizer jobs for a Slurm cluster with A100s
scripts/ build-and-test loop in a CUDA container; sync-and-run helper for the cluster
```

MIT licensed.
