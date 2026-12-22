#pragma once

namespace mgg {

struct WgradParams {
  const void* P;          // [slots][R]
  const void* Q;          // [rows][C]
  void* dW;               // [E][R][C]
  const int* offsets;     // [E+1], clamped to [0, slots]
  const int* p_rows;      // optional gather for P
  const int* q_rows;      // optional gather for Q
  int E, R, C;
  int slots;
  int tiles_m, tiles_n;   // ceil(R / BM), ceil(C / BN)
};

}  // namespace mgg
