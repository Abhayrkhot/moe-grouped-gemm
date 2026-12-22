// Included by the per-(dtype, epilogue) translation units. Expects MGG_T, MGG_EPI,
// MGG_GET and MGG_INFO to be defined. Splitting the instantiations over four
// translation units lets the build compile them in parallel.
#include <cuda_runtime.h>

#include "configs.h"
#include "grouped_gemm.cuh"
#include "launch.h"

namespace mgg {
namespace {

template <typename Cfg, bool NTL>
void launch_one(const GemmParams& p, int grid, cudaStream_t stream) {
  using K = decltype(&grouped_gemm_kernel<MGG_T, Cfg, NTL, MGG_EPI>);
  static const cudaError_t attr = [] {
    cudaError_t e = cudaFuncSetAttribute(grouped_gemm_kernel<MGG_T, Cfg, NTL, MGG_EPI>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::SMEM_BYTES);
    if (e != cudaSuccess) return e;
    return cudaFuncSetAttribute(grouped_gemm_kernel<MGG_T, Cfg, NTL, MGG_EPI>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  }();
  (void)sizeof(K);
  if (attr != cudaSuccess) return;  // reported by the caller's cudaGetLastError
  grouped_gemm_kernel<MGG_T, Cfg, NTL, MGG_EPI><<<grid, Cfg::THREADS, Cfg::SMEM_BYTES, stream>>>(p);
}

template <typename Cfg, bool NTL>
KernelInfo info_one() {
  cudaFuncAttributes a{};
  cudaFuncGetAttributes(&a, grouped_gemm_kernel<MGG_T, Cfg, NTL, MGG_EPI>);
  return KernelInfo{a.numRegs, static_cast<int>(a.localSizeBytes), Cfg::SMEM_BYTES, Cfg::THREADS};
}

}  // namespace

Launcher MGG_GET(int cfg, bool nt) {
  static const Launcher table[kNumConfigs][2] = {
#define MGG_X(BM, BN, BK, WM, WN, S, G)                                   \
  {&launch_one<TileConfig<BM, BN, BK, WM, WN, S, G>, false>,              \
   &launch_one<TileConfig<BM, BN, BK, WM, WN, S, G>, true>},
      MGG_CONFIGS(MGG_X)
#undef MGG_X
  };
  return table[cfg][nt ? 1 : 0];
}

KernelInfo MGG_INFO(int cfg, bool nt) {
  using InfoFn = KernelInfo (*)();
  static const InfoFn table[kNumConfigs][2] = {
#define MGG_X(BM, BN, BK, WM, WN, S, G)                                   \
  {&info_one<TileConfig<BM, BN, BK, WM, WN, S, G>, false>,                \
   &info_one<TileConfig<BM, BN, BK, WM, WN, S, G>, true>},
      MGG_CONFIGS(MGG_X)
#undef MGG_X
  };
  return table[cfg][nt ? 1 : 0]();
}

}  // namespace mgg
