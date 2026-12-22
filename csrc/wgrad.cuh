// Weight-gradient grouped GEMM: for every expert g
//     dW[g] [R][C] = sum over the rows s of g of  P[s][R]^T * Q[s][C]
// where P is stored [rows][R] and Q is stored [rows][C], each read through an optional row index
// (tokens gathered in place); with no index, row s of the expert is slot s of the sorted order. The reduction runs over the expert's own
// rows, so its length varies per expert (an expert with no rows gets zeros).
//   dW_up   = d_gu^T x_gathered          (P = d_gu [slots][2I],  Q = x via q_rows)  -> [2I][H]
//   dW_down = dy_gathered^T act_scaled   (P = dy via p_rows,     Q = act [slots][I]) -> [H][I]
// Both operand tiles arrive row-major in (slot, column) and are turned around by ldmatrix.trans.
#pragma once

#include "common.cuh"
#include "wgrad_params.h"

namespace mgg {


template <int BM_, int BN_, int BK_, int WARPS_M_, int WARPS_N_, int STAGES_, int GROUP_M_>
struct WgradConfig {
  static constexpr int BM = BM_, BN = BN_, BK = BK_, WARPS_M = WARPS_M_, WARPS_N = WARPS_N_, STAGES = STAGES_;
  static constexpr int GROUP_M = GROUP_M_;
  static constexpr int THREADS = 32 * WARPS_M * WARPS_N;
  static constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
  static constexpr int MT = WM / 16, NT = WN / 8;
  static constexpr int KSTEPS = BK / 16;
  static constexpr int A_STAGE = BK * BM, B_STAGE = BK * BN;
  static constexpr int MAIN_BYTES = STAGES * (A_STAGE + B_STAGE) * 2;
  static constexpr int EPI_BYTES = WARPS_M * WARPS_N * WM * (WN + 8) * 2;
  static constexpr int SMEM_BYTES = MAIN_BYTES > EPI_BYTES ? MAIN_BYTES : EPI_BYTES;
  static_assert(WM % 16 == 0 && WN % 16 == 0 && BK % 16 == 0, "warp tile must be a multiple of 16x16");
  static_assert(KSTEPS % 2 == 0 && STAGES >= 2, "even k-steps, at least two stages");
  static_assert(THREADS % (BM / 8) == 0 && THREADS % (BN / 8) == 0, "chunk columns must tile the block");
  static_assert(BK % (THREADS / (BM / 8)) == 0 && BK % (THREADS / (BN / 8)) == 0, "slab loads must split evenly");
};

template <typename T, typename Cfg>
__global__ void __launch_bounds__(Cfg::THREADS) wgrad_kernel(const WgradParams p) {
  constexpr int BM = Cfg::BM, BN = Cfg::BN, BK = Cfg::BK, STAGES = Cfg::STAGES, THREADS = Cfg::THREADS;
  constexpr int WM = Cfg::WM, WN = Cfg::WN, MT = Cfg::MT, NT = Cfg::NT, KSTEPS = Cfg::KSTEPS;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  T* sA = reinterpret_cast<T*>(smem_raw);
  T* sB = sA + STAGES * Cfg::A_STAGE;

  const int tiles_per_g = p.tiles_m * p.tiles_n;
  const int g = blockIdx.x / tiles_per_g;
  int tile_m, tile_n;
  raster_tile<Cfg::GROUP_M>(blockIdx.x % tiles_per_g, p.tiles_m, p.tiles_n, tile_m, tile_n);
  const int begin = min(max(p.offsets[g], 0), p.slots);
  const int cnt = min(max(p.offsets[g + 1], begin), p.slots) - begin;
  const int m0 = tile_m * BM, n0 = tile_n * BN;
  const int R = p.R, C = p.C;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / Cfg::WARPS_N, wn = warp % Cfg::WARPS_N;
  const int k_tiles = ceil_div(cnt > 0 ? cnt : 0, BK);

  constexpr int A_CH = BM / 8, A_RS = THREADS / A_CH, A_N = BK / A_RS;
  constexpr int B_CH = BN / 8, B_RS = THREADS / B_CH, B_N = BK / B_RS;
  const int a_r0 = tid / A_CH, a_c = (tid & (A_CH - 1)) * 8;
  const int b_r0 = tid / B_CH, b_c = (tid & (B_CH - 1)) * 8;
  const bool a_col_ok = m0 + a_c < R, b_col_ok = n0 + b_c < C;
  const T* P = reinterpret_cast<const T*>(p.P);
  const T* Q = reinterpret_cast<const T*>(p.Q);

  auto load_slab = [&](int stage, int kt) {
    const int k0 = kt * BK;
    T* a = sA + stage * Cfg::A_STAGE;
    T* b = sB + stage * Cfg::B_STAGE;
#pragma unroll
    for (int i = 0; i < A_N; ++i) {
      const int r = a_r0 + i * A_RS;
      const bool ok = a_col_ok && k0 + r < cnt;
      const int slot = begin + (ok ? k0 + r : 0);
      const int src = p.p_rows ? p.p_rows[slot] : slot;
      cp_async_16(a + tile_offset<BM>(r, a_c), ok ? P + (size_t)src * R + m0 + a_c : P, ok);
    }
#pragma unroll
    for (int i = 0; i < B_N; ++i) {
      const int r = b_r0 + i * B_RS;
      const bool ok = b_col_ok && k0 + r < cnt;
      const int slot = begin + (ok ? k0 + r : 0);
      const int src = p.q_rows ? p.q_rows[slot] : slot;
      cp_async_16(b + tile_offset<BN>(r, b_c), ok ? Q + (size_t)src * C + n0 + b_c : Q, ok);
    }
  };

  // ldmatrix.trans coordinates: A tile is [k][m], B tile is [k][n].
  const int a_row = (lane >> 4) * 8 + (lane & 7);
  const int a_col = wm * WM + ((lane >> 3) & 1) * 8;
  const int b_row = lane & 15;
  const int b_col = wn * WN + (lane >> 4) * 8;
  auto frags = [&](uint32_t (&af)[MT][4], uint32_t (&bf)[NT][2], int stage, int kk) {
    const T* a = sA + stage * Cfg::A_STAGE;
    const T* b = sB + stage * Cfg::B_STAGE;
#pragma unroll
    for (int i = 0; i < MT; ++i) ldmatrix_x4_trans(af[i], a + tile_offset<BM>(kk + a_row, a_col + i * 16));
#pragma unroll
    for (int j = 0; j < NT; j += 2) {
      uint32_t r[4];
      ldmatrix_x4_trans(r, b + tile_offset<BN>(kk + b_row, b_col + j * 8));
      bf[j][0] = r[0];
      bf[j][1] = r[1];
      bf[j + 1][0] = r[2];
      bf[j + 1][1] = r[3];
    }
  };

  float acc[MT][NT][4] = {};
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_slab(s, s);
    cp_async_commit();
  }
  uint32_t af[2][MT][4], bf[2][NT][2];
  if (k_tiles > 0) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    frags(af[0], bf[0], 0, 0);
  }
  for (int kt = 0; kt < k_tiles; ++kt) {
    const int st = kt % STAGES;
#pragma unroll
    for (int s = 0; s < KSTEPS; ++s) {
      if (s == KSTEPS - 1) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
      }
      if (s + 1 < KSTEPS)
        frags(af[(s + 1) % 2], bf[(s + 1) % 2], st, (s + 1) * 16);
      else if (kt + 1 < k_tiles)
        frags(af[0], bf[0], (kt + 1) % STAGES, 0);
      if (s == 0) {
        const int next = kt + STAGES - 1;
        if (next < k_tiles) load_slab(next % STAGES, next);
        cp_async_commit();
      }
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) Dt<T>::mma(acc[i][j], af[s % 2][i], bf[s % 2][j][0], bf[s % 2][j][1]);
    }
  }
  cp_async_wait<0>();

  const int gq = lane >> 2, t = lane & 3;
  constexpr int C_LD = WN + 8;
  __syncthreads();
  T* sC = reinterpret_cast<T*>(smem_raw) + warp * WM * C_LD;
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        *reinterpret_cast<uint32_t*>(sC + (i * 16 + gq + 8 * h) * C_LD + j * 8 + 2 * t) =
            Dt<T>::pack(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
  __syncwarp();
  constexpr int CPR = WN / 8;
  T* out = reinterpret_cast<T*>(p.dW) + (size_t)g * R * C;
#pragma unroll 4
  for (int c = lane; c < WM * CPR; c += 32) {
    const int r = c / CPR, col = (c % CPR) * 8;
    const int grow = m0 + wm * WM + r, gcol = n0 + wn * WN + col;
    if (grow < R && gcol < C)
      *reinterpret_cast<int4*>(out + (size_t)grow * C + gcol) = *reinterpret_cast<const int4*>(sC + r * C_LD + col);
  }
}

}  // namespace mgg
