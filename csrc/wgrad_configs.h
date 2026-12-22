#pragma once
// BM (rows of dW), BN (columns of dW), BK (tokens per slab), WARPS_M, WARPS_N, STAGES, GROUP_M
// clang-format off
#define MGG_WGRAD_CONFIGS(X)      \
  X(128, 128, 32, 2, 4, 4, 8)     \
  X(128, 256, 32, 2, 4, 4, 8)     \
  X(256, 128, 32, 4, 2, 4, 8)     \
  X( 64, 128, 32, 2, 2, 4, 8)     \
  X( 64,  64, 32, 2, 2, 5, 8)     \
  X(128, 128, 64, 2, 4, 3, 8)
// clang-format on
namespace mgg {
struct WgradDesc {
  int bm, bn, bk, warps_m, warps_n, stages, group_m;
};
inline constexpr WgradDesc kWgradConfigs[] = {
#define MGG_X(BM, BN, BK, WM, WN, S, G) {BM, BN, BK, WM, WN, S, G},
    MGG_WGRAD_CONFIGS(MGG_X)
#undef MGG_X
};
inline constexpr int kNumWgradConfigs = sizeof(kWgradConfigs) / sizeof(kWgradConfigs[0]);
}  // namespace mgg
