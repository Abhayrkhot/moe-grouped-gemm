// PyTorch bindings. Everything here validates its inputs; the kernels trust them.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <optional>

#include "configs.h"
#include "launch.h"
#include "wgrad_configs.h"

namespace mgg {
namespace {

using torch::Tensor;

void check_cuda(const Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_idx(const std::optional<Tensor>& t, const char* name, int64_t rows, const Tensor& like) {
  if (!t) return;
  check_cuda(*t, name);
  TORCH_CHECK(t->scalar_type() == torch::kInt32, name, " must be int32");
  TORCH_CHECK(t->dim() == 1 && t->size(0) >= rows, name, " must have at least ", rows, " entries");
  TORCH_CHECK(t->device() == like.device(), name, " is on a different device");
}

Launcher pick(torch::ScalarType dt, int epi, int cfg, bool nt) {
  const bool half = dt == torch::kHalf;
  if (epi == EPI_PLAIN) return half ? get_fp16_plain(cfg, nt) : get_bf16_plain(cfg, nt);
  return half ? get_fp16_swiglu(cfg, nt) : get_bf16_swiglu(cfg, nt);
}

bool config_supported_on_current_device(int cfg) {
  int dev = 0, optin = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  // Both layouts of a config use the same shared memory.
  return info_fp16_plain(cfg, true).smem_bytes <= optin;
}

}  // namespace

bool config_supported(int64_t cfg, int64_t device) {
  TORCH_CHECK(cfg >= 0 && cfg < kNumConfigs, "config id out of range");
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  return config_supported_on_current_device(static_cast<int>(cfg));
}

std::vector<int64_t> config_desc(int64_t cfg) {
  TORCH_CHECK(cfg >= 0 && cfg < kNumConfigs, "config id out of range");
  const auto& c = kConfigs[cfg];
  return {c.bm, c.bn, c.bk, c.warps_m, c.warps_n, c.stages, c.group_m};
}

int64_t num_configs() { return kNumConfigs; }

std::vector<int64_t> kernel_info(torch::ScalarType dt, int64_t epi, int64_t cfg, bool nt) {
  TORCH_CHECK(cfg >= 0 && cfg < kNumConfigs, "config id out of range");
  const bool half = dt == torch::kHalf;
  KernelInfo k = epi == EPI_PLAIN ? (half ? info_fp16_plain(cfg, nt) : info_bf16_plain(cfg, nt))
                                  : (half ? info_fp16_swiglu(cfg, nt) : info_bf16_swiglu(cfg, nt));
  return {k.regs, k.local_bytes, k.smem_bytes, k.threads};
}

// Tile table for `offsets` (int32 [E+1], cumulative row counts) and tile height `bm`.
// `total_rows` is the capacity of the token dimension (an upper bound on offsets[E]).
Tensor make_schedule(const Tensor& offsets, int64_t bm, int64_t total_rows) {
  check_cuda(offsets, "offsets");
  TORCH_CHECK(offsets.scalar_type() == torch::kInt32 && offsets.dim() == 1, "offsets must be int32 [E+1]");
  const int64_t E = offsets.size(0) - 1;
  TORCH_CHECK(E >= 1 && E <= kMaxExperts, "number of experts must be in [1, ", kMaxExperts, "]");
  TORCH_CHECK(bm > 0 && total_rows >= 0 && total_rows < (1LL << 31), "invalid bm / total_rows");
  const c10::cuda::CUDAGuard guard(offsets.device());
  const int max_tiles = max_tiles_bound(total_rows, static_cast<int>(E), static_cast<int>(bm));
  Tensor table = torch::empty({static_cast<int64_t>(max_tiles) + 1, 4}, offsets.options());
  build_schedule(offsets.data_ptr<int>(), static_cast<int>(E), static_cast<int>(bm), max_tiles,
                 static_cast<int>(total_rows), reinterpret_cast<TileEntry*>(table.data_ptr<int>()), at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return table;
}

// out = grouped_gemm(a, w, schedule): see grouped_gemm.cuh.
//   a        [rows, K] (gathered through a_rows when given: then a is [n_src, K])
//   w        [E, N, K] when w_nk, else [E, K, N]
//   out      [*, N] or [*, N/2] for SwiGLU; written at row c_rows[slot] or slot
void grouped_gemm(const Tensor& a, const Tensor& w, const Tensor& sched, Tensor& out, std::optional<Tensor> a_rows,
                  std::optional<Tensor> c_rows, std::optional<Tensor> row_scale, int64_t slots, int64_t cfg,
                  bool w_nk, int64_t epi) {
  check_cuda(a, "a");
  check_cuda(w, "w");
  check_cuda(sched, "schedule");
  check_cuda(out, "out");
  TORCH_CHECK(a.scalar_type() == torch::kHalf || a.scalar_type() == torch::kBFloat16, "a must be float16 or bfloat16");
  TORCH_CHECK(w.scalar_type() == a.scalar_type() && out.scalar_type() == a.scalar_type(),
              "a, w and out must share a dtype");
  TORCH_CHECK(a.device() == w.device() && a.device() == out.device() && a.device() == sched.device(),
              "all tensors must be on one device");
  TORCH_CHECK(cfg >= 0 && cfg < kNumConfigs, "config id out of range");
  TORCH_CHECK(epi == EPI_PLAIN || epi == EPI_SWIGLU, "unknown epilogue");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 3 && out.dim() == 2, "a [rows,K], w [E,*,*], out [rows,*]");
  const int64_t E = w.size(0);
  const int64_t N = w_nk ? w.size(1) : w.size(2);
  const int64_t K = w_nk ? w.size(2) : w.size(1);
  TORCH_CHECK(a.size(1) == K, "a has K=", a.size(1), " but w has K=", K);
  TORCH_CHECK(K % 8 == 0 && N % 8 == 0, "K and N must be multiples of 8 (16-byte chunks)");
  TORCH_CHECK(epi == EPI_PLAIN || N % 16 == 0, "SwiGLU needs an even gate/up split: N % 16 == 0");
  const int64_t n_out = epi == EPI_SWIGLU ? N / 2 : N;
  TORCH_CHECK(out.size(1) == n_out, "out must have ", n_out, " columns");
  TORCH_CHECK(w.numel() < (1LL << 40) && a.numel() < (1LL << 40), "tensor too large");
  TORCH_CHECK(slots >= 0 && slots < (1LL << 31), "slots out of range");
  const auto& cd = kConfigs[cfg];
  const int64_t max_tiles = sched.size(0) - 1;
  TORCH_CHECK(sched.dim() == 2 && sched.size(1) == 4 && sched.scalar_type() == torch::kInt32 && max_tiles >= 0,
              "schedule must be the int32 [tiles+1, 4] table from make_schedule");
  TORCH_CHECK(max_tiles >= max_tiles_bound(slots, static_cast<int>(E), cd.bm),
              "schedule was built for fewer rows or another tile height than this call needs");
  check_idx(a_rows, "a_rows", slots, a);
  check_idx(c_rows, "c_rows", slots, a);
  if (!a_rows) TORCH_CHECK(a.size(0) >= slots, "a has fewer rows than slots");
  if (!c_rows) TORCH_CHECK(out.size(0) >= slots, "out has fewer rows than slots");
  if (row_scale) {
    check_cuda(*row_scale, "row_scale");
    TORCH_CHECK(row_scale->scalar_type() == torch::kFloat32 && row_scale->numel() >= slots,
                "row_scale must be float32 with one entry per slot");
  }
  if (slots == 0) return;

  const c10::cuda::CUDAGuard guard(a.device());
  TORCH_CHECK(config_supported_on_current_device(static_cast<int>(cfg)), "config ", cfg,
              " needs more shared memory than this GPU offers per block; see mgg.config_supported()");
  GemmParams p{};
  p.A = a.data_ptr();
  p.W = w.data_ptr();
  p.C = out.data_ptr();
  p.sched = reinterpret_cast<const TileEntry*>(sched.data_ptr<int>());
  p.a_rows = a_rows ? a_rows->data_ptr<int>() : nullptr;
  p.c_rows = c_rows ? c_rows->data_ptr<int>() : nullptr;
  p.row_scale = row_scale ? row_scale->data_ptr<float>() : nullptr;
  p.N = static_cast<int>(N);
  p.K = static_cast<int>(K);
  const int bn_out = epi == EPI_SWIGLU ? cd.bn / 2 : cd.bn;
  p.tiles_n = static_cast<int>((n_out + bn_out - 1) / bn_out);
  p.w_stride = N * K;
  const int64_t grid = max_tiles * p.tiles_n;
  TORCH_CHECK(grid < (1LL << 31), "grid too large");
  const cudaError_t err = pick(a.scalar_type(), static_cast<int>(epi), static_cast<int>(cfg),
                               w_nk)(p, static_cast<int>(grid), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "grouped_gemm launch failed: ", cudaGetErrorString(err));
}

std::vector<torch::Tensor> route_permute(const torch::Tensor& topk_ids, int64_t num_experts,
                                         const std::optional<torch::Tensor>& weights);
torch::Tensor combine(const torch::Tensor& out, int64_t topk);

torch::Tensor swiglu_fwd(const torch::Tensor& gu, const std::optional<torch::Tensor>& scale);
torch::Tensor swiglu_bwd(const torch::Tensor& gu, const torch::Tensor& d_act);
torch::Tensor dot_rows(const torch::Tensor& dy, const torch::Tensor& o, int64_t topk);
torch::Tensor combine_weighted(const torch::Tensor& o, const torch::Tensor& w, int64_t topk);

int64_t num_wgrad_configs() { return kNumWgradConfigs; }
std::vector<int64_t> wgrad_config_desc(int64_t cfg) {
  TORCH_CHECK(cfg >= 0 && cfg < kNumWgradConfigs, "wgrad config id out of range");
  const auto& c = kWgradConfigs[cfg];
  return {c.bm, c.bn, c.bk, c.warps_m, c.warps_n, c.stages, c.group_m};
}
bool wgrad_config_supported(int64_t cfg, int64_t device) {
  TORCH_CHECK(cfg >= 0 && cfg < kNumWgradConfigs, "wgrad config id out of range");
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  int dev = 0, optin = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  return wgrad_smem_bytes(static_cast<int>(cfg)) <= optin;
}

// dW[g] = P[rows of g]^T Q[rows of g]  (see wgrad.cuh). P [rows, R] and Q [rows, C], each optionally gathered
// through p_rows / q_rows; out [E, R, C].
void wgrad(const Tensor& P, const Tensor& Q, const Tensor& offsets, Tensor& out, std::optional<Tensor> p_rows,
           std::optional<Tensor> q_rows, int64_t slots, int64_t cfg) {
  check_cuda(P, "P");
  check_cuda(Q, "Q");
  check_cuda(offsets, "offsets");
  check_cuda(out, "out");
  TORCH_CHECK(P.scalar_type() == torch::kHalf || P.scalar_type() == torch::kBFloat16, "P must be fp16/bf16");
  TORCH_CHECK(Q.scalar_type() == P.scalar_type() && out.scalar_type() == P.scalar_type(), "dtype mismatch");
  TORCH_CHECK(offsets.scalar_type() == torch::kInt32 && offsets.dim() == 1, "offsets must be int32 [E+1]");
  TORCH_CHECK(P.device() == Q.device() && P.device() == offsets.device() && P.device() == out.device(),
              "all tensors must be on one device");
  TORCH_CHECK(P.dim() == 2 && Q.dim() == 2 && out.dim() == 3, "P [slots,R], Q [rows,C], out [E,R,C]");
  const int64_t E = offsets.size(0) - 1, R = P.size(1), C = Q.size(1);
  TORCH_CHECK(E >= 1 && out.size(0) == E && out.size(1) == R && out.size(2) == C, "out must be [E, R, C]");
  TORCH_CHECK(R % 8 == 0 && C % 8 == 0, "R and C must be multiples of 8");
  TORCH_CHECK(cfg >= 0 && cfg < kNumWgradConfigs, "wgrad config id out of range");
  TORCH_CHECK(slots >= 0, "slots must be non-negative");
  check_idx(p_rows, "p_rows", slots, P);
  check_idx(q_rows, "q_rows", slots, P);
  if (!p_rows) TORCH_CHECK(P.size(0) >= slots, "P has fewer rows than slots");
  if (!q_rows) TORCH_CHECK(Q.size(0) >= slots, "Q has fewer rows than slots");
  TORCH_CHECK(out.numel() < (1LL << 40) && slots < (1LL << 31), "tensor too large");
  const c10::cuda::CUDAGuard guard(P.device());
  TORCH_CHECK(wgrad_config_supported(cfg, P.get_device()), "wgrad config ", cfg, " needs more shared memory than this GPU offers");
  const auto& cd = kWgradConfigs[cfg];
  WgradParams p{};
  p.P = P.data_ptr();
  p.Q = Q.data_ptr();
  p.dW = out.data_ptr();
  p.offsets = offsets.data_ptr<int>();
  p.p_rows = p_rows ? p_rows->data_ptr<int>() : nullptr;
  p.q_rows = q_rows ? q_rows->data_ptr<int>() : nullptr;
  p.E = static_cast<int>(E);
  p.R = static_cast<int>(R);
  p.C = static_cast<int>(C);
  p.slots = static_cast<int>(slots);
  p.tiles_m = static_cast<int>((R + cd.bm - 1) / cd.bm);
  p.tiles_n = static_cast<int>((C + cd.bn - 1) / cd.bn);
  const int64_t grid = E * p.tiles_m * p.tiles_n;
  TORCH_CHECK(grid < (1LL << 31), "grid too large");
  auto launcher = P.scalar_type() == torch::kHalf ? get_wgrad_fp16(static_cast<int>(cfg)) : get_wgrad_bf16(static_cast<int>(cfg));
  const cudaError_t err = launcher(p, static_cast<int>(grid), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "wgrad launch failed: ", cudaGetErrorString(err));
}

bool cublas_grouped_available();
void cublas_grouped(const std::vector<int64_t>& counts, int64_t N, int64_t K, const torch::Tensor& ptrs);

}  // namespace mgg

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("grouped_gemm", &mgg::grouped_gemm);
  m.def("route_permute", &mgg::route_permute, py::arg("topk_ids"), py::arg("num_experts"), py::arg("weights") = py::none());
  m.def("combine", &mgg::combine);
  m.def("cublas_grouped_available", &mgg::cublas_grouped_available);
  m.def("cublas_grouped", &mgg::cublas_grouped);
  m.def("swiglu_fwd", &mgg::swiglu_fwd, py::arg("gu"), py::arg("scale") = py::none());
  m.def("swiglu_bwd", &mgg::swiglu_bwd);
  m.def("dot_rows", &mgg::dot_rows);
  m.def("combine_weighted", &mgg::combine_weighted);
  m.def("wgrad", &mgg::wgrad);
  m.def("num_wgrad_configs", &mgg::num_wgrad_configs);
  m.def("wgrad_config_desc", &mgg::wgrad_config_desc);
  m.def("wgrad_config_supported", &mgg::wgrad_config_supported);
  m.def("make_schedule", &mgg::make_schedule);
  m.def("config_desc", &mgg::config_desc);
  m.def("config_supported", &mgg::config_supported);
  m.def("num_configs", &mgg::num_configs);
  m.def("kernel_info", &mgg::kernel_info);
}
