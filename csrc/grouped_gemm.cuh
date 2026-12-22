// Grouped GEMM for mixture-of-experts: one launch computes, for every expert g,
//     C[rows of g] = A[rows of g] * W_g          (rows of g = offsets[g] .. offsets[g+1])
// where the experts have different (and routing-dependent) numbers of rows.
//
// Structure (per block): one BM x BN output tile of one expert, K consumed in BK slabs
// through a STAGES-deep cp.async ring, XOR-swizzled shared memory, ldmatrix fragment loads
// double-buffered across k-steps, mma.sync m16n8k16 with FP32 accumulators, and an
// epilogue staged through shared memory so every warp store writes whole 128-byte lines.
// The tile -> (expert, rows) assignment comes from a schedule table (schedule.cuh), so
// the grid is sized from an upper bound and surplus blocks exit at once: there is no
// host-side synchronization on the routing, and the launch can be captured in a CUDA graph.
//
// Fusions that remove whole kernels and memory round trips from an MoE layer:
//   * a_rows   gathers A rows through an index (tokens are read in place, never permuted),
//   * c_rows   scatters output rows through an index,
//   * row_scale multiplies each output row (the routing weight) in FP32,
//   * EPI_SWIGLU: W holds gate and up projections stacked as [2I]; the block loads matching
//     8-column groups of both side by side, so each thread owns a (gate, up) pair in
//     registers and writes silu(gate) * up, half the output traffic, no intermediate.
//
// W layouts: kNT = W_g stored [N][K] (the nn.Linear layout), kNN = W_g stored [K][N].
// Requires K % 8 == 0 and N % 8 == 0 so every 16-byte chunk is fully inside or outside.
#pragma once

#include <type_traits>

#include "common.cuh"
#include "params.h"

namespace mgg {

template <int BM_, int BN_, int BK_, int WARPS_M_, int WARPS_N_, int STAGES_, int GROUP_M_>
struct TileConfig {
  static constexpr int BM = BM_, BN = BN_, BK = BK_, WARPS_M = WARPS_M_, WARPS_N = WARPS_N_, STAGES = STAGES_;
  static constexpr int GROUP_M = GROUP_M_;
  static constexpr int THREADS = 32 * WARPS_M * WARPS_N;
  static constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;  // warp tile
  static constexpr int MT = WM / 16, NT = WN / 8;             // mma tiles per warp
  static constexpr int KSTEPS = BK / 16;
  static constexpr int A_STAGE = BM * BK;
  static constexpr int B_STAGE = BK * BN;  // same element count whichever way W is stored
  static constexpr int MAIN_BYTES = STAGES * (A_STAGE + B_STAGE) * 2;
  static constexpr int EPI_BYTES_PLAIN = WARPS_M * WARPS_N * WM * (WN + 8) * 2;
  static constexpr int SMEM_BYTES = MAIN_BYTES > EPI_BYTES_PLAIN ? MAIN_BYTES : EPI_BYTES_PLAIN;
  static_assert(WM % 16 == 0 && WN % 16 == 0 && BK % 16 == 0, "warp tile must be a multiple of 16x16");
  static_assert(KSTEPS % 2 == 0, "fragment double-buffering needs an even number of k-steps");
  static_assert(STAGES >= 2, "need at least two pipeline stages");
  static_assert((BM * BK / 8) % THREADS == 0 && (BK * BN / 8) % THREADS == 0,
                "slab loads must split evenly over the block");
  static_assert(THREADS % (BK / 8) == 0 && THREADS % (BN / 8) == 0, "chunk columns must tile the block");
};

// W row/column index -> global index. In SwiGLU mode the BN local indices alternate in
// groups of 8 between "gate" and "up" columns of the same 8 outputs: local chunk 2p is
// gate[8p..8p+7], chunk 2p+1 is up[8p..8p+7], so the two land in adjacent n8 mma tiles.
// Returns -1 when the index falls outside the output (the chunk is zero-filled).
template <int EPI>
__device__ __forceinline__ int map_n(int local, int tile_n, int BN, int N) {
  if constexpr (EPI == EPI_PLAIN) {
    const int g = tile_n * BN + local;
    return g < N ? g : -1;
  } else {
    const int I = N / 2;
    const int chunk = local >> 3;
    const int out = tile_n * (BN / 2) + (chunk >> 1) * 8 + (local & 7);
    return out < I ? ((chunk & 1) ? I : 0) + out : -1;
  }
}

template <typename T, typename Cfg, bool NT_LAYOUT, int EPI>
__device__ __forceinline__ void load_fragments(uint32_t (&af)[Cfg::MT][4], uint32_t (&bf)[Cfg::NT][2], const T* a,
                                               const T* b, int kk, int a_row, int a_col, int b_row, int b_col) {
  constexpr int AC = Cfg::BK, BC = NT_LAYOUT ? Cfg::BK : Cfg::BN;
#pragma unroll
  for (int i = 0; i < Cfg::MT; ++i) ldmatrix_x4(af[i], a + tile_offset<AC>(a_row + i * 16, kk + a_col));
#pragma unroll
  for (int j = 0; j < Cfg::NT; j += 2) {
    uint32_t r[4];
    if constexpr (NT_LAYOUT)  // [n][k] tile is already the "col" operand
      ldmatrix_x4(r, b + tile_offset<BC>(b_row + j * 8, kk + b_col));
    else  // [k][n] tile: transposed loads
      ldmatrix_x4_trans(r, b + tile_offset<BC>(kk + b_row, b_col + j * 8));
    bf[j][0] = r[0];
    bf[j][1] = r[1];
    bf[j + 1][0] = r[2];
    bf[j + 1][1] = r[3];
  }
}

template <typename T, typename Cfg>
__device__ __forceinline__ void mma_step(float (&acc)[Cfg::MT][Cfg::NT][4], const uint32_t (&af)[Cfg::MT][4],
                                         const uint32_t (&bf)[Cfg::NT][2]) {
#pragma unroll
  for (int i = 0; i < Cfg::MT; ++i)
#pragma unroll
    for (int j = 0; j < Cfg::NT; ++j) Dt<T>::mma(acc[i][j], af[i], bf[j][0], bf[j][1]);
}

template <typename T, typename Cfg, bool NT_LAYOUT, int EPI>
__global__ void __launch_bounds__(Cfg::THREADS) grouped_gemm_kernel(const GemmParams p) {
  constexpr int BM = Cfg::BM, BN = Cfg::BN, BK = Cfg::BK, STAGES = Cfg::STAGES, THREADS = Cfg::THREADS;
  constexpr int WM = Cfg::WM, WN = Cfg::WN, MT = Cfg::MT, NT = Cfg::NT, KSTEPS = Cfg::KSTEPS;
  constexpr int BN_OUT = EPI == EPI_SWIGLU ? BN / 2 : BN;  // output columns per block
  constexpr int WN_OUT = EPI == EPI_SWIGLU ? WN / 2 : WN;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  T* sA = reinterpret_cast<T*>(smem_raw);
  T* sB = sA + STAGES * Cfg::A_STAGE;

  // ---- find this block's tile
  const TileEntry hdr = p.sched[0];
  const int total_tiles = hdr.group;
  if (hdr.row_begin != BM) __trap();  // schedule built for another BM: refuse rather than corrupt
  if (total_tiles < 0) __trap();      // routing needed more tiles than the schedule was sized for
  const int pid = blockIdx.x;
  if (pid >= total_tiles * p.tiles_n) return;
  int tile_m, tile_n;
  raster_tile<Cfg::GROUP_M>(pid, total_tiles, p.tiles_n, tile_m, tile_n);
  const TileEntry tile = p.sched[1 + tile_m];
  const int rows = tile.rows;
  const int K = p.K, N = p.N;
  const int N_out = EPI == EPI_SWIGLU ? N / 2 : N;
  const T* W = reinterpret_cast<const T*>(p.W) + (size_t)tile.group * p.w_stride;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / Cfg::WARPS_N, wn = warp % Cfg::WARPS_N;
  const int k_tiles = ceil_div(K, BK);
  // A warp row that lies entirely below the last valid row of a partial tile has no output to produce. It still
  // takes part in the slab loads and barriers (the B tile is shared) but skips its fragment loads and MMAs, so a
  // 70-row tile in a 128-row configuration costs about as much tensor work as a 70-row tile in a 64-row one.
  const bool warp_active = wm * WM < rows;

  // ---- global -> shared slab loads. Each thread owns one 16-byte column chunk and every
  // (THREADS / chunks-per-row)-th row, so its source addresses advance by constants.
  constexpr int A_CH = BK / 8, A_RS = THREADS / A_CH, A_N = BM / A_RS;
  const int a_r0 = tid / A_CH, a_c = (tid & (A_CH - 1)) * 8;
  const T* a_src[A_N];
  bool a_ok[A_N];
#pragma unroll
  for (int i = 0; i < A_N; ++i) {
    const int r = a_r0 + i * A_RS;
    a_ok[i] = r < rows;
    const int slot = tile.row_begin + (a_ok[i] ? r : 0);
    const int src_row = p.a_rows ? p.a_rows[slot] : slot;
    a_src[i] = reinterpret_cast<const T*>(p.A) + (size_t)src_row * K + a_c;
  }

  // B: NT layout [BN][BK] tile, chunk columns walk K; NN layout [BK][BN] tile, chunk columns walk N.
  constexpr int B_CH = NT_LAYOUT ? BK / 8 : BN / 8;
  constexpr int B_RS = THREADS / B_CH;
  constexpr int B_N = (NT_LAYOUT ? BN : BK) / B_RS;
  static_assert(B_N >= 1, "B tile too small for this block size");
  const int b_r0 = tid / B_CH, b_c = (tid & (B_CH - 1)) * 8;
  const T* b_src[B_N];
  bool b_ok[B_N];
#pragma unroll
  for (int i = 0; i < B_N; ++i) {
    if constexpr (NT_LAYOUT) {  // smem row = output column n; global W row n, K contiguous
      const int n = map_n<EPI>(b_r0 + i * B_RS, tile_n, BN, N);
      b_ok[i] = n >= 0;
      b_src[i] = W + (size_t)(b_ok[i] ? n : 0) * K + b_c;
    } else {  // smem column chunk = output columns n..n+7; global W[k][n]
      const int n = map_n<EPI>(b_c, tile_n, BN, N);
      b_ok[i] = n >= 0;
      b_src[i] = W + (b_ok[i] ? n : 0);
    }
  }

  auto load_slab = [&](int stage, int kt) {
    const int k0 = kt * BK;
    T* a = sA + stage * Cfg::A_STAGE;
    T* b = sB + stage * Cfg::B_STAGE;
#pragma unroll
    for (int i = 0; i < A_N; ++i) {
      const bool ok = a_ok[i] && k0 + a_c < K;
      cp_async_16(a + tile_offset<BK>(a_r0 + i * A_RS, a_c), ok ? a_src[i] + k0 : reinterpret_cast<const T*>(p.A), ok);
    }
#pragma unroll
    for (int i = 0; i < B_N; ++i) {
      if constexpr (NT_LAYOUT) {
        const bool ok = b_ok[i] && k0 + b_c < K;
        cp_async_16(b + tile_offset<BK>(b_r0 + i * B_RS, b_c), ok ? b_src[i] + k0 : W, ok);
      } else {
        const int kr = k0 + b_r0 + i * B_RS;
        const bool ok = b_ok[i] && kr < K;
        cp_async_16(b + tile_offset<BN>(b_r0 + i * B_RS, b_c), ok ? b_src[i] + (size_t)kr * N : W, ok);
      }
    }
  };

  // ---- per-lane ldmatrix coordinates (lane i addresses row i % 8 of matrix i / 8)
  const int a_row = wm * WM + (lane & 15);
  const int a_col = (lane >> 4) * 8;
  const int b_row = NT_LAYOUT ? wn * WN + (lane >> 4) * 8 + (lane & 7) : (lane & 15);
  const int b_col = NT_LAYOUT ? ((lane >> 3) & 1) * 8 : wn * WN + (lane >> 4) * 8;
  auto stage_a = [&](int s) { return sA + s * Cfg::A_STAGE; };
  auto stage_b = [&](int s) { return sB + s * Cfg::B_STAGE; };

  float acc[MT][NT][4] = {};

  // Prologue: STAGES-1 slabs in flight; every iteration commits exactly one group
  // (possibly empty) so the wait_group counts stay exact.
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_slab(s, s);
    cp_async_commit();
  }

  // The main loop is instantiated twice, with and without MMA work, and a warp-uniform branch picks one.
  // Guarding each fragment load and MMA with a runtime flag instead would cost ~20% of the mainloop's speed:
  // the compiler could no longer schedule the loads and MMAs as one straight-line block.
  auto mainloop = [&](auto active_tag) {
    constexpr bool ACTIVE = decltype(active_tag)::value;
    uint32_t af[2][MT][4], bf[2][NT][2];
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if constexpr (ACTIVE)
      load_fragments<T, Cfg, NT_LAYOUT, EPI>(af[0], bf[0], stage_a(0), stage_b(0), 0, a_row, a_col, b_row, b_col);
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int st = kt % STAGES;
#pragma unroll
      for (int s = 0; s < KSTEPS; ++s) {
        if (s == KSTEPS - 1) {
          // Slab kt+1 has landed after this wait; the barrier also orders every warp's
          // reads of slab kt-1's buffer before it is refilled below.
          cp_async_wait<STAGES - 2>();
          __syncthreads();
        }
        if constexpr (ACTIVE) {
          if (s + 1 < KSTEPS) {
            load_fragments<T, Cfg, NT_LAYOUT, EPI>(af[(s + 1) % 2], bf[(s + 1) % 2], stage_a(st), stage_b(st),
                                                   (s + 1) * 16, a_row, a_col, b_row, b_col);
          } else if (kt + 1 < k_tiles) {
            const int nst = (kt + 1) % STAGES;
            load_fragments<T, Cfg, NT_LAYOUT, EPI>(af[0], bf[0], stage_a(nst), stage_b(nst), 0, a_row, a_col, b_row,
                                                   b_col);
          }
        }
        if (s == 0) {
          const int next = kt + STAGES - 1;
          if (next < k_tiles) load_slab(next % STAGES, next);
          cp_async_commit();
        }
        if constexpr (ACTIVE) mma_step<T, Cfg>(acc, af[s % 2], bf[s % 2]);
      }
    }
  };
  if constexpr (Cfg::WARPS_M == 1) {
    mainloop(std::true_type{});  // a single warp row always has valid rows
  } else {
    if (warp_active)
      mainloop(std::true_type{});
    else
      mainloop(std::false_type{});
  }
  cp_async_wait<0>();

  // ---- epilogue: registers -> shared (per-warp tile) -> global, 16 bytes per lane.
  const int g = lane >> 2, t = lane & 3;  // accumulator rows g, g+8; columns 2t, 2t+1
  constexpr int C_LD = WN_OUT + 8;
  __syncthreads();  // pipeline buffers are free; reuse them for the C tiles
  T* sC = reinterpret_cast<T*>(smem_raw) + warp * WM * C_LD;
#pragma unroll
  for (int i = 0; i < MT; ++i) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = i * 16 + g + 8 * h;
      float scale = 1.f;
      if (p.row_scale) {
        const int slot = tile.row_begin + wm * WM + r;
        scale = (wm * WM + r < rows) ? p.row_scale[slot] : 0.f;
      }
      if constexpr (EPI == EPI_PLAIN) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
          *reinterpret_cast<uint32_t*>(sC + r * C_LD + j * 8 + 2 * t) =
              Dt<T>::pack(acc[i][j][2 * h] * scale, acc[i][j][2 * h + 1] * scale);
      } else {
#pragma unroll
        for (int j = 0; j < NT; j += 2) {  // (gate, up) of the same 8 outputs sit in tiles j, j+1
          float o[2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float gate = acc[i][j][2 * h + e], up = acc[i][j + 1][2 * h + e];
            // fast reciprocal: the exact divide costs ~40 instructions per output, ~10% of a K=4096 tile
            o[e] = __fdividef(gate, 1.f + __expf(-gate)) * up * scale;
          }
          *reinterpret_cast<uint32_t*>(sC + r * C_LD + (j / 2) * 8 + 2 * t) = Dt<T>::pack(o[0], o[1]);
        }
      }
    }
  }
  __syncwarp();
  // A warp store covers whole 128-byte lines: consecutive lanes take consecutive chunks of a row.
  constexpr int CPR = WN_OUT / 8;  // chunks per row
  T* C = reinterpret_cast<T*>(p.C);
#pragma unroll 4
  for (int c = lane; c < WM * CPR; c += 32) {
    const int r = c / CPR, col = (c % CPR) * 8;
    const int local_row = wm * WM + r;
    const int gcol = tile_n * BN_OUT + wn * WN_OUT + col;
    if (local_row < rows && gcol < N_out) {
      const int slot = tile.row_begin + local_row;
      const int dst = p.c_rows ? p.c_rows[slot] : slot;
      *reinterpret_cast<int4*>(C + (size_t)dst * N_out + gcol) = *reinterpret_cast<const int4*>(sC + r * C_LD + col);
    }
  }
}

}  // namespace mgg
