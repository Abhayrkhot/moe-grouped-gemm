# Design notes

## The problem

A mixture-of-experts layer sends each token to `topk` of `E` experts. After routing, expert `g` multiplies
its own `m_g` tokens by its own weights, and the `m_g` are different on every batch and often very uneven.
The straightforward implementation sorts the tokens, then loops over experts calling a dense GEMM per
expert. That has three costs:

* `E` launches per GEMM, and a host-side read of the counts (a GPU to CPU synchronization) to size them;
* small experts leave the GPU empty, because a dense GEMM of 30 rows cannot fill 108 SMs;
* every step between the GEMMs (permute, activation, un-permute, weighted sum) is its own kernel that
  reads and writes the whole activation tensor.

`mgg` replaces all of it with a handful of launches whose sizes are fixed by shapes alone, so they never
wait on the routing and can be captured in a CUDA graph.

## Dataflow of one forward pass

```
topk_ids, topk_weights
   |  route_permute   histogram -> scan -> scatter           (3 launches, stable counting sort)
   v
offsets[E+1], order[T*topk], a_rows[T*topk], sorted_w[T*topk]
   |  build_schedule  tile table: tile -> (expert, rows)     (1 launch, 1 block)
   v
x --(gather via a_rows)--> GEMM1 [slots,H]x[H->2I] + SwiGLU epilogue --> h [slots, I]
h ----------------------> GEMM2 [slots,I]x[I->H], rows scattered to (token,k) order --> o [T*topk, H]
o --------------------------------------------------------------------------> combine (FP32 sum over k) --> y
```

Tokens are never permuted in memory. GEMM1 reads them through `a_rows`; GEMM2 writes each row straight to
its (token, k) position through `c_rows`, so combining is a contiguous sum over `k`.

## The grouped GEMM kernel

One block computes one `BM x BN` tile of one expert's output. Inside the block:

* `K` is consumed in `BK` slabs through a `STAGES`-deep ring of shared-memory buffers filled by `cp.async`
  (16-byte, L1-bypassing), so the loads for slab `k+STAGES-1` are in flight while slab `k` is multiplied;
* shared memory is XOR-swizzled so both the `cp.async` stores and the `ldmatrix` loads are free of bank
  conflicts without padding;
* fragments are double-buffered across k-steps: the `ldmatrix` for step `s+1` is issued before the `mma.sync`
  of step `s`, and the slab barrier sits before the last k-step's MMAs, not after them;
* accumulators are FP32; MMAs are `m16n8k16` (FP16 or BF16);
* the epilogue goes registers -> shared -> global so each warp store writes whole 128-byte lines.

### Scheduling without a host round trip

The tile-to-work mapping is a table built on the GPU from the cumulative expert offsets: entry `i` holds
`(expert, first row, rows)`. A block loads its entry with one 16-byte read. The grid is sized from an upper
bound that depends only on shapes, `ceil(slots / BM) + min(E, slots)` tiles of `BM` rows (each non-empty expert
wastes less than one tile), and surplus blocks return immediately. So the launch configuration never depends on
the routing, which is what makes CUDA graph capture possible. A header entry records the tile height the table
was built for; a mismatch (or a routing that outgrows the bound) traps instead of silently corrupting memory.
Blocks are rasterized in groups of `GROUP_M` tile rows so that blocks resident together share A and B panels in L2.

### Fusions

| fusion | what it removes |
|:--|:--|
| gather (`a_rows`) | a permuted copy of the activations (`slots x H`) |
| scatter (`c_rows`) | a separate un-permute pass |
| row scale | a separate multiply by the routing weight |
| SwiGLU epilogue | the `slots x 2I` intermediate and the activation kernel |

The SwiGLU epilogue loads matching 8-column groups of the gate and up projections side by side in the B tile
(`W` is not repacked), so after the MMAs each thread holds a (gate, up) pair in two adjacent accumulator tiles and
writes `silu(gate) * up` directly, half the output traffic of a plain GEMM.

### Tile configurations

Twenty `(BM, BN, BK, warps, stages, rasterization)` shapes are compiled. Large tiles serve experts with hundreds of tokens;
`BM = 16 or 32` serves the few-tokens-per-expert decode regime, where a 128-row tile would be mostly padding.
`select_config` applies a rule fitted to A100 sweeps (`bench/fit_heuristic.py`) from the average rows per expert, with
separate tables for the plain and the fused-SwiGLU epilogue; on a GPU with less shared memory it falls back to the
supported configuration with the nearest tile shape. `config=` overrides it, and `config="tune"` (or `mgg.autotune`)
times every supported configuration once on the real data and caches the winner per shape class.

### Partial tiles

An expert with 70 rows in a 128-row configuration leaves half of the block's MMA work on zero-filled rows. Skipping
the MMAs of the idle warp rows is tempting and was tried, but it needs the warps of one block to take different
paths around the slab barriers, which CUDA does not allow (`compute-sanitizer --tool synccheck` flags it), and
guarding every fragment load and MMA with a runtime flag instead cost about 20% of the full-tile speed because the
compiler could no longer schedule them as one straight-line block. The kernel therefore pays for the padding, and
the tile-configuration rule weighs it: small tiles (`BM` of 16 to 64) for experts with few rows.

## Routing

`route_permute` is a stable counting sort: per-block histograms, one scan over (expert, block) that also turns
the histograms into per-block starting positions, then a scatter in which each block places its chunk in input
order. Pairs of the same expert inside a warp are ranked with `__match_any_sync`, and a small per-(warp, expert)
count table gives the offset across warps. The result equals `torch.argsort(ids, stable=True)` exactly, which the
tests assert, so the layout is deterministic and the final outputs are bit-reproducible (no floating-point atomics
anywhere in the forward pass).

## Backward

All three gradient products are grouped launches:

* `d act = w * (dy[token] @ W_down)`: the forward kernel again, `dy` gathered, routing weight in the epilogue;
* `dx`: the forward kernel on `W_up` read as `[K][N]`, rows scattered to (token, k) order and summed by `combine`;
* `dW_up`, `dW_down`: a separate weight-gradient kernel. The reduction runs over each expert's own tokens, so its
  length varies per expert; an expert with no tokens gets a zero gradient. Both operands are gathered in place.

SwiGLU forward/backward and the routing-weight gradient (`<dy[t], o[t,k]>`) are small FP32 elementwise kernels.

## Correctness methodology

* Every output is compared with a **float64** reference. The tolerance is "at most twice the error PyTorch itself makes
  computing the same thing in the same dtype" plus a rounding floor, so it tightens automatically for FP16 and loosens
  for BF16. A test that feeds the checker wrong results (a swapped expert, a misplaced row) confirms it is not vacuous.
* Every tile configuration, both dtypes and both weight layouts are tested on shapes that are not multiples of any tile
  (`N = 200`, `K = 328`), with experts of 0, 1, 7, 127, 129 and 300 rows and empty experts.
* Gradients are checked against float64 autograd through the reference loop.
* The sorted layout is checked for exact equality with a stable argsort, over expert counts up to 1024.
* The forward is run under `torch.cuda.set_sync_debug_mode("error")` and captured in a CUDA graph and replayed with
  different routings.
* `slurm/sanitize.sbatch` runs the suite under `compute-sanitizer` (memcheck, racecheck, synccheck, initcheck).

## Integration

The kernels are registered as `torch.library` custom ops with fake implementations (`mgg/ops.py`), so
`torch.compile` (including the inductor backend), `torch.export` and `torch.library.opcheck` treat them as opaque,
shape-checked calls. Compiled and eager forward and backward are bit-identical in the tests, because they run the
same kernels in the same order. Kernel attributes (opt-in dynamic shared memory) are set once per device, so
multi-GPU processes work; launch failures are returned and raised, never swallowed.

## Contract and limits

* Ampere or newer (`mma.sync`, `cp.async`); tested on A100 (sm_80) and RTX 3050 Ti (sm_86). Hopper runs the same
  kernels but not its `wgmma` path.
* FP16 and BF16 inputs, FP32 accumulation. `K % 8 == 0` and `N % 8 == 0` (16-byte chunks); SwiGLU needs `N % 16 == 0`.
* At most 1024 experts. Index tensors are `int32`. Offsets outside `[0, slots]` or decreasing are clamped when the
  schedule is built, so a bad routing shrinks the work and cannot address memory outside the token dimension; the
  *values* in `a_rows` / `c_rows` are trusted (they are device data, and checking them would cost a synchronization).
* Weights are expected contiguous as `[E, N, K]` (`w_nk=True`) or `[E, K, N]`.
