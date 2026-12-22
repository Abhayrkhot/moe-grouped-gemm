// Included by wgrad_fp16.cu / wgrad_bf16.cu; expects MGG_T and MGG_WGET.
#include <cuda_runtime.h>

#include "launch.h"
#include "wgrad.cuh"
#include "wgrad_configs.h"

namespace mgg {
namespace {

template <typename Cfg>
void launch_wgrad(const WgradParams& p, int grid, cudaStream_t stream) {
  static const cudaError_t attr = cudaFuncSetAttribute(wgrad_kernel<MGG_T, Cfg>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       Cfg::SMEM_BYTES);
  if (attr != cudaSuccess) return;  // surfaced by the caller's cudaGetLastError
  wgrad_kernel<MGG_T, Cfg><<<grid, Cfg::THREADS, Cfg::SMEM_BYTES, stream>>>(p);
}

}  // namespace

WgradLauncher MGG_WGET(int cfg) {
  static const WgradLauncher table[kNumWgradConfigs] = {
#define MGG_X(BM, BN, BK, WM, WN, S, G) &launch_wgrad<WgradConfig<BM, BN, BK, WM, WN, S, G>>,
      MGG_WGRAD_CONFIGS(MGG_X)
#undef MGG_X
  };
  return table[cfg];
}

#ifdef MGG_WGRAD_SMEM
int wgrad_smem_bytes(int cfg) {
  static const int table[kNumWgradConfigs] = {
#define MGG_X(BM, BN, BK, WM, WN, S, G) WgradConfig<BM, BN, BK, WM, WN, S, G>::SMEM_BYTES,
      MGG_WGRAD_CONFIGS(MGG_X)
#undef MGG_X
  };
  return table[cfg];
}
#endif

}  // namespace mgg
