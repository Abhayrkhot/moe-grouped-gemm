// Included by the per-(dtype, epilogue) translation units. Expects MGG_T, MGG_EPI,
// MGG_GET and MGG_INFO to be defined. Splitting the instantiations over four
// translation units lets the build compile them in parallel.
#include <cuda_runtime.h>

#include <mutex>

#include "configs.h"
#include "grouped_gemm.cuh"
#include "launch.h"

namespace mgg {
namespace {

// cudaFuncSetAttribute applies to the current device only, so it is done once per device, not once per process.
template <typename Cfg, bool NTL>
cudaError_t launch_one(const GemmParams& p, int grid, cudaStream_t stream) {
  constexpr int kMaxDevices = 64;
  static std::once_flag once[kMaxDevices];
  static cudaError_t attr[kMaxDevices];
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return e;
  if (dev < 0 || dev >= kMaxDevices) return cudaErrorInvalidDevice;
  std::call_once(once[dev], [&] {
    attr[dev] = cudaFuncSetAttribute(grouped_gemm_kernel<MGG_T, Cfg, NTL, MGG_EPI>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::SMEM_BYTES);
    if (attr[dev] == cudaSuccess)
      attr[dev] = cudaFuncSetAttribute(grouped_gemm_kernel<MGG_T, Cfg, NTL, MGG_EPI>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  });
  if (attr[dev] != cudaSuccess) return attr[dev];
  grouped_gemm_kernel<MGG_T, Cfg, NTL, MGG_EPI><<<grid, Cfg::THREADS, Cfg::SMEM_BYTES, stream>>>(p);
  return cudaGetLastError();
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
