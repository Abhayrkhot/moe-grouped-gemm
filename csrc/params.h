// Kernel launch parameters: host-safe (no device code), shared by the bindings and the kernels.
#pragma once
#include "schedule.h"

namespace mgg {

enum Epilogue : int { EPI_PLAIN = 0, EPI_SWIGLU = 1 };

struct GemmParams {
  const void* A;               // [rows][K], or gathered through a_rows
  const void* W;               // [E][N][K] (NT) or [E][K][N] (NN)
  void* C;                     // [rows][N_out], or scattered through c_rows
  const TileEntry* sched;      // header + tiles
  const int* a_rows;           // optional: source row of A for each slot
  const int* c_rows;           // optional: destination row of C for each slot
  const float* row_scale;      // optional: per-slot output scale
  int N;                       // columns of W (2I for SwiGLU)
  int K;
  int tiles_n;                 // tiles across the output width
  long long w_stride;          // elements per expert in W (N * K)
};

}  // namespace mgg
