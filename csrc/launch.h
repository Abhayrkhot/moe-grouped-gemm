#pragma once
#include <cuda_runtime.h>

#include "params.h"
#include "schedule.h"

namespace mgg {

using Launcher = void (*)(const GemmParams&, int grid, cudaStream_t);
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

void build_schedule(const int* offsets, int E, int BM, int max_tiles, TileEntry* table, cudaStream_t stream);

}  // namespace mgg
