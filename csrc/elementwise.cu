// Elementwise and small-reduction kernels of the MoE layer's training path.
//   swiglu_fwd   act[s] = silu(gate[s]) * up[s] * scale[s]          gu = [gate | up] rows of width 2I
//   swiglu_bwd   d_gu[s] = (d_gate, d_up) from d_act and the saved gu
//   dot_rows     out[t, k] = sum_h dy[t, h] * o[t * topk + k, h]    (routing-weight gradient)
//   combine_w    y[t] = sum_k w[t, k] * o[t * topk + k]
// All FP32 internally. Rows are 16-byte vectorized (widths are multiples of 8).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "common.cuh"

namespace mgg {
namespace {

__device__ __forceinline__ float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }

template <typename T>
__device__ __forceinline__ void unpack8(const int4& v, float (&f)[8]) {
  const T* e = reinterpret_cast<const T*>(&v);
#pragma unroll
  for (int j = 0; j < 8; ++j) f[j] = Dt<T>::to_float(e[j]);
}
template <typename T>
__device__ __forceinline__ int4 pack8(const float (&f)[8]) {
  int4 o;
  uint32_t* p = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int j = 0; j < 4; ++j) p[j] = Dt<T>::pack(f[2 * j], f[2 * j + 1]);
  return o;
}

template <typename T>
__global__ void __launch_bounds__(256) swiglu_fwd_kernel(const T* __restrict__ gu, const float* __restrict__ scale,
                                                         T* __restrict__ act, int I) {
  const int s = blockIdx.x;
  const float sc = scale ? scale[s] : 1.f;
  for (int c = threadIdx.x * 8; c < I; c += blockDim.x * 8) {
    float g[8], u[8], o[8];
    unpack8<T>(*reinterpret_cast<const int4*>(gu + (size_t)s * 2 * I + c), g);
    unpack8<T>(*reinterpret_cast<const int4*>(gu + (size_t)s * 2 * I + I + c), u);
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = silu(g[j]) * u[j] * sc;
    *reinterpret_cast<int4*>(act + (size_t)s * I + c) = pack8<T>(o);
  }
}

template <typename T>
__global__ void __launch_bounds__(256) swiglu_bwd_kernel(const T* __restrict__ gu, const T* __restrict__ d_act,
                                                         T* __restrict__ d_gu, int I) {
  const int s = blockIdx.x;
  for (int c = threadIdx.x * 8; c < I; c += blockDim.x * 8) {
    float g[8], u[8], d[8], dg[8], du[8];
    unpack8<T>(*reinterpret_cast<const int4*>(gu + (size_t)s * 2 * I + c), g);
    unpack8<T>(*reinterpret_cast<const int4*>(gu + (size_t)s * 2 * I + I + c), u);
    unpack8<T>(*reinterpret_cast<const int4*>(d_act + (size_t)s * I + c), d);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float sg = __fdividef(1.f, 1.f + __expf(-g[j]));
      dg[j] = d[j] * u[j] * sg * (1.f + g[j] * (1.f - sg));  // d/dg [g * sigmoid(g)] = sg * (1 + g * (1 - sg))
      du[j] = d[j] * g[j] * sg;
    }
    *reinterpret_cast<int4*>(d_gu + (size_t)s * 2 * I + c) = pack8<T>(dg);
    *reinterpret_cast<int4*>(d_gu + (size_t)s * 2 * I + I + c) = pack8<T>(du);
  }
}

template <typename T>
__global__ void __launch_bounds__(256) dot_rows_kernel(const T* __restrict__ dy, const T* __restrict__ o,
                                                       float* __restrict__ out, int topk, int H) {
  const int tk = blockIdx.x, t = tk / topk;
  float acc = 0.f;
  for (int c = threadIdx.x * 8; c < H; c += blockDim.x * 8) {
    float a[8], b[8];
    unpack8<T>(*reinterpret_cast<const int4*>(dy + (size_t)t * H + c), a);
    unpack8<T>(*reinterpret_cast<const int4*>(o + (size_t)tk * H + c), b);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += a[j] * b[j];
  }
  __shared__ float red[8];
  acc = warp_reduce_sum(acc);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) s += red[w];
    out[tk] = s;
  }
}

template <typename T>
__global__ void __launch_bounds__(128) combine_w_kernel(const T* __restrict__ o, const float* __restrict__ w,
                                                        T* __restrict__ y, int topk, int H) {
  const int t = blockIdx.x;
  for (int c = threadIdx.x * 8; c < H; c += blockDim.x * 8) {
    float acc[8] = {};
    for (int k = 0; k < topk; ++k) {
      float v[8];
      unpack8<T>(*reinterpret_cast<const int4*>(o + ((size_t)t * topk + k) * H + c), v);
      const float wk = w[(size_t)t * topk + k];
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] += wk * v[j];
    }
    *reinterpret_cast<int4*>(y + (size_t)t * H + c) = pack8<T>(acc);
  }
}

void check_half(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous(), name, " must be a contiguous CUDA tensor");
  TORCH_CHECK(t.scalar_type() == torch::kHalf || t.scalar_type() == torch::kBFloat16, name, " must be fp16/bf16");
}

#define MGG_DISPATCH(DT, ...)                                              \
  if ((DT) == torch::kHalf) {                                              \
    using T = __half;                                                      \
    __VA_ARGS__;                                                           \
  } else {                                                                 \
    using T = __nv_bfloat16;                                               \
    __VA_ARGS__;                                                           \
  }

}  // namespace

torch::Tensor swiglu_fwd(const torch::Tensor& gu, const std::optional<torch::Tensor>& scale) {
  check_half(gu, "gu");
  TORCH_CHECK(gu.dim() == 2 && gu.size(1) % 16 == 0, "gu must be [slots, 2I] with I % 8 == 0");
  const int64_t S = gu.size(0), I = gu.size(1) / 2;
  if (scale) TORCH_CHECK(scale->is_cuda() && scale->scalar_type() == torch::kFloat32 && scale->numel() >= S, "bad scale");
  const c10::cuda::CUDAGuard guard(gu.device());
  torch::Tensor act = torch::empty({S, I}, gu.options());
  if (S == 0) return act;
  const float* sc = scale ? scale->data_ptr<float>() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
  MGG_DISPATCH(gu.scalar_type(), swiglu_fwd_kernel<T><<<S, 256, 0, st>>>(reinterpret_cast<const T*>(gu.data_ptr()), sc,
                                                                         reinterpret_cast<T*>(act.data_ptr()), (int)I));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return act;
}

torch::Tensor swiglu_bwd(const torch::Tensor& gu, const torch::Tensor& d_act) {
  check_half(gu, "gu");
  check_half(d_act, "d_act");
  TORCH_CHECK(gu.size(0) == d_act.size(0) && gu.size(1) == 2 * d_act.size(1) && gu.scalar_type() == d_act.scalar_type(),
              "shape/dtype mismatch");
  const int64_t S = gu.size(0), I = d_act.size(1);
  TORCH_CHECK(I % 8 == 0, "I must be a multiple of 8");
  const c10::cuda::CUDAGuard guard(gu.device());
  torch::Tensor d_gu = torch::empty_like(gu);
  if (S == 0) return d_gu;
  auto st = at::cuda::getCurrentCUDAStream();
  MGG_DISPATCH(gu.scalar_type(),
               swiglu_bwd_kernel<T><<<S, 256, 0, st>>>(reinterpret_cast<const T*>(gu.data_ptr()),
                                                       reinterpret_cast<const T*>(d_act.data_ptr()),
                                                       reinterpret_cast<T*>(d_gu.data_ptr()), (int)I));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return d_gu;
}

torch::Tensor dot_rows(const torch::Tensor& dy, const torch::Tensor& o, int64_t topk) {
  check_half(dy, "dy");
  check_half(o, "o");
  TORCH_CHECK(o.size(0) == dy.size(0) * topk && o.size(1) == dy.size(1) && dy.scalar_type() == o.scalar_type(),
              "o must be [T * topk, H] for dy [T, H]");
  TORCH_CHECK(dy.size(1) % 8 == 0, "H must be a multiple of 8");
  const c10::cuda::CUDAGuard guard(dy.device());
  torch::Tensor out = torch::empty({dy.size(0), topk}, dy.options().dtype(torch::kFloat32));
  if (o.size(0) == 0) return out;
  auto st = at::cuda::getCurrentCUDAStream();
  MGG_DISPATCH(dy.scalar_type(),
               dot_rows_kernel<T><<<o.size(0), 256, 0, st>>>(reinterpret_cast<const T*>(dy.data_ptr()),
                                                             reinterpret_cast<const T*>(o.data_ptr()),
                                                             out.data_ptr<float>(), (int)topk, (int)dy.size(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor combine_weighted(const torch::Tensor& o, const torch::Tensor& w, int64_t topk) {
  check_half(o, "o");
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.scalar_type() == torch::kFloat32 && w.numel() == o.size(0),
              "w must be float32 with one weight per row of o");
  TORCH_CHECK(topk >= 1 && o.size(0) % topk == 0 && o.size(1) % 8 == 0, "bad shape");
  const int64_t tokens = o.size(0) / topk, H = o.size(1);
  const c10::cuda::CUDAGuard guard(o.device());
  torch::Tensor y = torch::empty({tokens, H}, o.options());
  if (tokens == 0) return y;
  auto st = at::cuda::getCurrentCUDAStream();
  MGG_DISPATCH(o.scalar_type(),
               combine_w_kernel<T><<<tokens, 128, 0, st>>>(reinterpret_cast<const T*>(o.data_ptr()), w.data_ptr<float>(),
                                                      reinterpret_cast<T*>(y.data_ptr()), (int)topk, (int)H));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

}  // namespace mgg
