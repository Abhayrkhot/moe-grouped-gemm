#pragma once
#include <cuda_runtime.h>

#include "params.h"
#include "wgrad_params.h"
#include "schedule.h"

namespace mgg {

using Launcher = cudaError_t (*)(const GemmParams&, int grid, cudaStream_t);
struct KernelInfo {
  int regs, local_bytes, smem_bytes, threads;
};

Launcher get_fp16_plain(int cfg, bool nt);
Launcher get_fp16_swiglu(int cfg, bool nt);
Launcher get_bf16_plain(int cfg, bool nt);
Launcher get_bf16_swiglu(int cfg, bool nt);
KernelInfo info_fp16_plain(int cfg, bool nt);
KernelInfo info_fp16_swiglu(int cfg, bool nt);
KernelInfo info_bf16_plain(int cfg, bool nt);
KernelInfo info_bf16_swiglu(int cfg, bool nt);

void build_schedule(const int* offsets, int E, int BM, int max_tiles, int total_rows, TileEntry* table,
                    cudaStream_t stream);

using WgradLauncher = cudaError_t (*)(const WgradParams&, int grid, cudaStream_t);
WgradLauncher get_wgrad_fp16(int cfg);
WgradLauncher get_wgrad_bf16(int cfg);
int wgrad_smem_bytes(int cfg);  // identical for both dtypes

}  // namespace mgg
