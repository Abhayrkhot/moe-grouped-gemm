// Tile configurations: BM, BN, BK, WARPS_M, WARPS_N, STAGES, GROUP_M.
// The id is the position in this list. Large tiles serve experts with many tokens, small
// BM serves the few-tokens-per-expert (decode) regime where a 128-row tile would be mostly padding.
#pragma once

// clang-format off
#define MGG_CONFIGS(X)            \
  X(128, 256, 32, 2, 4, 4, 8)     \
  X(256, 128, 32, 4, 2, 4, 8)     \
  X(128, 128, 32, 2, 4, 4, 8)     \
  X(128, 128, 32, 2, 2, 4, 8)     \
  X( 64, 128, 32, 2, 2, 4, 8)     \
  X( 64,  64, 32, 2, 2, 5, 8)     \
  X( 32, 128, 64, 2, 4, 4, 8)     \
  X( 16, 128, 64, 1, 4, 5, 8)     \
  X(128, 256, 64, 2, 4, 3, 8)     \
  X(256, 128, 64, 4, 2, 3, 8)     \
  X(128, 128, 32, 2, 4, 3, 8)     \
  X(128, 128, 32, 2, 2, 3, 8)     \
  X( 64, 128, 64, 2, 2, 3, 8)     \
  X( 64, 256, 32, 2, 4, 4, 8)     \
  X( 32, 256, 64, 2, 4, 3, 8)     \
  X( 16, 256, 64, 1, 4, 4, 8)     \
  X(128, 256, 32, 2, 4, 3, 8)     \
  X(128, 256, 32, 2, 4, 5, 8)     \
  X(128, 256, 32, 2, 4, 4, 4)     \
  X(128, 256, 32, 2, 4, 4, 16)
// clang-format on

namespace mgg {
struct ConfigDesc {
  int bm, bn, bk, warps_m, warps_n, stages, group_m;
};
inline constexpr ConfigDesc kConfigs[] = {
#define MGG_X(BM, BN, BK, WM, WN, S, G) {BM, BN, BK, WM, WN, S, G},
    MGG_CONFIGS(MGG_X)
#undef MGG_X
};
inline constexpr int kNumConfigs = sizeof(kConfigs) / sizeof(kConfigs[0]);
}  // namespace mgg
