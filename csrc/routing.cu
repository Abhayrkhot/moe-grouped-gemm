// Routing kernels: turn top-k expert ids into the sorted layout the grouped GEMM consumes, and
// fold the per-expert outputs back into tokens.
//
//   route_permute : stable counting sort of the T*topk (token, k) pairs by expert id.
//                   Three launches (block histograms, scan, scatter), no host synchronization.
//                   Stable, so the layout is deterministic and equals torch.argsort(stable=True).
//   combine       : y[t] = sum_k out[t*topk + k], FP32 accumulation, one rounding.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cub/block/block_scan.cuh>

#include "common.cuh"
#include "schedule.h"

namespace mgg {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunk = 4096;  // pairs per block in the histogram and scatter passes

// Expert ids come from device data the host never sees. An id outside [0, E) would index shared memory out of
// bounds, so it is clamped: a corrupt router gives a wrong layout (mgg.set_debug(True) reports it), never a fault.
__device__ __forceinline__ int clamp_id(int id, int E) { return min(max(id, 0), E - 1); }

__global__ void __launch_bounds__(kThreads)
    hist_kernel(const int* __restrict__ ids, int n, int E, int* __restrict__ hist) {
  extern __shared__ int sh[];
  for (int e = threadIdx.x; e < E; e += kThreads) sh[e] = 0;
  __syncthreads();
  const int base = blockIdx.x * kChunk;
  for (int i = base + threadIdx.x; i < min(base + kChunk, n); i += kThreads) atomicAdd(&sh[clamp_id(ids[i], E)], 1);
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += kThreads) hist[blockIdx.x * E + e] = sh[e];
}

// Thread e owns expert e: offsets = exclusive scan of per-expert totals, and hist[b][e] is
// rewritten in place as the first output position of block b's pairs for expert e.
__global__ void __launch_bounds__(kMaxExperts)
    scan_kernel(int* __restrict__ hist, int nblocks, int E, int* __restrict__ offsets) {
  using Scan = cub::BlockScan<int, kMaxExperts>;
  __shared__ typename Scan::TempStorage tmp;
  const int e = threadIdx.x;
  int total = 0;
  if (e < E)
    for (int b = 0; b < nblocks; ++b) total += hist[b * E + e];
  int first, all;
  Scan(tmp).ExclusiveSum(total, first, all);
  if (e < E) {
    offsets[e] = first;
    int run = first;
    for (int b = 0; b < nblocks; ++b) {
      const int c = hist[b * E + e];
      hist[b * E + e] = run;
      run += c;
    }
  }
  if (e == 0) offsets[E] = all;
}

// Each block places its chunk in input order, kThreads pairs per round. Within a round, pairs of the
// same expert are ranked by (warp, lane): __match_any_sync ranks them inside a warp and a small
// per-(warp, expert) count table gives the offset across warps. run[e] carries the count between rounds.
__global__ void __launch_bounds__(kThreads)
    scatter_kernel(const int* __restrict__ ids, const float* __restrict__ weights, int n, int E, int topk,
                   const int* __restrict__ start, int* __restrict__ order, int* __restrict__ a_rows,
                   float* __restrict__ sorted_w) {
  extern __shared__ int sh[];
  int* cnt = sh;                    // [kWarps][E + 1]; column E is the out-of-range sentinel
  int* run = sh + kWarps * (E + 1);  // [E]
  for (int i = threadIdx.x; i < kWarps * (E + 1); i += kThreads) cnt[i] = 0;
  for (int e = threadIdx.x; e < E; e += kThreads) run[e] = start[blockIdx.x * E + e];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int base = blockIdx.x * kChunk;
  const int end = min(base + kChunk, n);
  for (int r0 = base; r0 < end; r0 += kThreads) {
    const int i = r0 + threadIdx.x;
    const bool valid = i < end;
    const int e = valid ? clamp_id(ids[i], E) : E;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    const int rank = __popc(peers & ((1u << lane) - 1u));
    const int c = __popc(peers);
    if (rank == 0) cnt[warp * (E + 1) + e] = c;
    __syncthreads();
    int before = 0, after = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const int v = cnt[w * (E + 1) + e];
      before += w < warp ? v : 0;
      after += w > warp ? v : 0;
    }
    const int pos = valid ? run[e] + before + rank : 0;
    __syncthreads();  // everyone has read run[] and cnt[] for this round
    if (rank == 0 && e < E) {
      if (after == 0) run[e] += before + c;  // last warp holding e advances the running count
      cnt[warp * (E + 1) + e] = 0;
    }
    if (valid) {
      order[pos] = i;
      a_rows[pos] = i / topk;
      if (weights) sorted_w[pos] = weights[i];
    }
    __syncthreads();  // run[] / cnt[] updates visible before the next round
  }
}

template <typename T>
__global__ void __launch_bounds__(128) combine_kernel(const T* __restrict__ out, T* __restrict__ y, int topk, int H) {
  const int t = blockIdx.x;
  for (int c = threadIdx.x * 8; c < H; c += blockDim.x * 8) {
    float acc[8] = {};
    for (int k = 0; k < topk; ++k) {
      const int4 v = *reinterpret_cast<const int4*>(out + ((size_t)t * topk + k) * H + c);
      const T* e = reinterpret_cast<const T*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] += Dt<T>::to_float(e[j]);
    }
    int4 o;
    uint32_t* po = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) po[j] = Dt<T>::pack(acc[2 * j], acc[2 * j + 1]);
    *reinterpret_cast<int4*>(y + (size_t)t * H + c) = o;
  }
}

}  // namespace

// topk_ids int32 [T, topk]; weights float32 [T, topk] or undefined.
// Returns (offsets [E+1], order [T*topk], a_rows [T*topk], sorted_weights [T*topk] or empty).
std::vector<torch::Tensor> route_permute(const torch::Tensor& topk_ids, int64_t num_experts,
                                         const std::optional<torch::Tensor>& weights) {
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.scalar_type() == torch::kInt32 &&
                  topk_ids.dim() == 2,
              "topk_ids must be a contiguous int32 CUDA tensor [T, topk]");
  TORCH_CHECK(num_experts >= 1 && num_experts <= kMaxExperts, "num_experts must be in [1, ", kMaxExperts, "]");
  const int64_t T = topk_ids.size(0), topk = topk_ids.size(1);
  const int64_t n = T * topk;
  TORCH_CHECK(n < (1LL << 31), "too many routed pairs");
  if (weights) {
    TORCH_CHECK(weights->is_cuda() && weights->is_contiguous() && weights->scalar_type() == torch::kFloat32 &&
                    weights->sizes() == topk_ids.sizes(),
                "weights must be a contiguous float32 tensor shaped like topk_ids");
  }
  const c10::cuda::CUDAGuard guard(topk_ids.device());
  const int E = static_cast<int>(num_experts);
  auto i32 = topk_ids.options();
  torch::Tensor offsets = torch::zeros({E + 1}, i32);
  torch::Tensor order = torch::empty({n}, i32), a_rows = torch::empty({n}, i32);
  torch::Tensor sorted_w = weights ? torch::empty({n}, weights->options()) : torch::empty({0}, topk_ids.options().dtype(torch::kFloat32));
  if (n == 0) return {offsets, order, a_rows, sorted_w};
  const int nblocks = static_cast<int>((n + kChunk - 1) / kChunk);
  torch::Tensor hist = torch::empty({static_cast<int64_t>(nblocks) * E}, i32);
  auto stream = at::cuda::getCurrentCUDAStream();
  hist_kernel<<<nblocks, kThreads, E * sizeof(int), stream>>>(topk_ids.data_ptr<int>(), static_cast<int>(n), E,
                                                              hist.data_ptr<int>());
  scan_kernel<<<1, kMaxExperts, 0, stream>>>(hist.data_ptr<int>(), nblocks, E, offsets.data_ptr<int>());
  const size_t smem = (kWarps * (E + 1) + E) * sizeof(int);
  scatter_kernel<<<nblocks, kThreads, smem, stream>>>(
      topk_ids.data_ptr<int>(), weights ? weights->data_ptr<float>() : nullptr, static_cast<int>(n), E,
      static_cast<int>(topk), hist.data_ptr<int>(), order.data_ptr<int>(), a_rows.data_ptr<int>(),
      weights ? sorted_w.data_ptr<float>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {offsets, order, a_rows, sorted_w};
}

// out [T*topk, H] in (token, k) order -> y [T, H].
torch::Tensor combine(const torch::Tensor& out, int64_t topk) {
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2, "out must be a contiguous CUDA matrix");
  TORCH_CHECK(out.scalar_type() == torch::kHalf || out.scalar_type() == torch::kBFloat16, "out must be fp16/bf16");
  TORCH_CHECK(topk >= 1 && out.size(0) % topk == 0, "rows of out must be a multiple of topk");
  const int64_t H = out.size(1), T = out.size(0) / topk;
  TORCH_CHECK(H % 8 == 0, "H must be a multiple of 8");
  const c10::cuda::CUDAGuard guard(out.device());
  torch::Tensor y = torch::empty({T, H}, out.options());
  if (T == 0) return y;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (out.scalar_type() == torch::kHalf)
    combine_kernel<__half><<<T, 128, 0, stream>>>(reinterpret_cast<const __half*>(out.data_ptr()),
                                                  reinterpret_cast<__half*>(y.data_ptr()), static_cast<int>(topk), static_cast<int>(H));
  else
    combine_kernel<__nv_bfloat16><<<T, 128, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(out.data_ptr()),
                                                         reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), static_cast<int>(topk), static_cast<int>(H));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

}  // namespace mgg
