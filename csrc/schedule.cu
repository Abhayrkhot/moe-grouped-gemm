#include <cub/block/block_scan.cuh>

#include "common.cuh"
#include "schedule.h"

namespace mgg {

// One block of kMaxExperts threads: thread g owns expert g. An exclusive scan of the
// per-expert tile counts gives each expert its slice of the table.
__global__ void __launch_bounds__(kMaxExperts)
    build_schedule_kernel(const int* __restrict__ offsets, int E, int BM, int max_tiles, int total_rows,
                          TileEntry* __restrict__ table) {
  using Scan = cub::BlockScan<int, kMaxExperts>;
  __shared__ typename Scan::TempStorage tmp;
  const int g = threadIdx.x;
  int begin = 0, cnt = 0;
  if (g < E) {
    // Offsets outside [0, total_rows] or decreasing are clamped, so a bad routing can only
    // shrink the work, never address memory outside the token dimension.
    begin = min(max(offsets[g], 0), total_rows);
    const int end = min(max(offsets[g + 1], begin), total_rows);
    cnt = end - begin;
  }
  const int tiles = ceil_div(cnt, BM);
  int first, total;
  Scan(tmp).ExclusiveSum(tiles, first, total);
  // Entry 0 is the header. A routing that needs more tiles than the bound was promised
  // is a caller bug: record it so the GEMM traps instead of reading past the table.
  if (g == 0) table[0] = TileEntry{total <= max_tiles ? total : -1, BM, E, 0};
  if (total > max_tiles) return;
  for (int j = 0; j < tiles; ++j) {
    const int r = j * BM;
    table[1 + first + j] = TileEntry{g, begin + r, min(BM, cnt - r), 0};
  }
}

void build_schedule(const int* offsets, int E, int BM, int max_tiles, int total_rows, TileEntry* table,
                    cudaStream_t stream) {
  build_schedule_kernel<<<1, kMaxExperts, 0, stream>>>(offsets, E, BM, max_tiles, total_rows, table);
}

}  // namespace mgg
