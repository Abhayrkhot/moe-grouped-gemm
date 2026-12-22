// Device helpers shared by every kernel: dtype traits (FP16 / BF16), PTX wrappers for
// cp.async / ldmatrix / mma.sync (sm_80+), and the tile swizzle.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mgg {

__host__ __device__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16-byte global -> shared copy that bypasses L1. !valid reads nothing and zero-fills.
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  const int src_bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(smem)), "l"(gmem),
               "r"(src_bytes)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(smem)));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(smem)));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Element traits: conversions and the m16n8k16 tensor-core instruction.
//   mma:  d += A (16x16, row-major) * B (16x8, col-major), FP32 accumulate.
//   Fragment layout (g = lane / 4, t = lane % 4):
//     a[0]: A[g][2t..2t+1]  a[1]: A[g+8][2t..]  a[2]: A[g][2t+8..]  a[3]: A[g+8][2t+8..]
//     b0:   B[2t..2t+1][g]  b1:   B[2t+8..2t+9][g]
//     d[0..1]: D[g][2t..2t+1]   d[2..3]: D[g+8][2t..2t+1]
template <typename T>
struct Dt;

template <>
struct Dt<__half> {
  static __device__ __forceinline__ float to_float(__half x) { return __half2float(x); }
  static __device__ __forceinline__ uint32_t pack(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
  }
  static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
};

template <>
struct Dt<__nv_bfloat16> {
  static __device__ __forceinline__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
  static __device__ __forceinline__ uint32_t pack(float lo, float hi) {
    __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
  }
  static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
};

// Block rasterization: maps a 1D block index to (tile_m, tile_n) so that consecutive
// blocks walk GROUP_M tile-rows column by column. Blocks resident together then share
// A row-panels and B column-panels in L2. tiles_m is a runtime value here because the
// number of M tiles depends on the routing.
template <int GROUP_M>
__device__ __forceinline__ void raster_tile(int pid, int tiles_m, int tiles_n, int& tile_m, int& tile_n) {
  const int per_group = GROUP_M * tiles_n;
  const int first_m = (pid / per_group) * GROUP_M;
  const int rows = min(tiles_m - first_m, GROUP_M);
  tile_m = first_m + (pid % per_group) % rows;
  tile_n = (pid % per_group) / rows;
}

// Element offset of (row, col) in a shared tile of COLS elements per row; col is a
// multiple of 8 (one 16-byte chunk). The chunk index is XORed with row bits so that
// 8 consecutive rows at one logical chunk (an ldmatrix phase) and 8 consecutive
// chunks of a row (a cp.async phase) each touch 8 distinct 16-byte bank groups.
template <int COLS>
__device__ __forceinline__ int tile_offset(int row, int col) {
  constexpr int CH = COLS / 8;
  static_assert(CH >= 2 && (CH & (CH - 1)) == 0, "swizzle needs a power-of-two number of 16-byte chunks per row");
  const int chunk = col / 8;
  int phys;
  if constexpr (CH >= 8)
    phys = chunk ^ (row & 7);
  else
    phys = chunk ^ ((row / (8 / CH)) & (CH - 1));
  return row * COLS + phys * 8;
}

}  // namespace mgg
