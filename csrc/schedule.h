// Tile schedule shared by the grouped GEMM kernels.
//
// Experts own consecutive row ranges [offsets[g], offsets[g+1]) of the token dimension.
// The schedule lists, for every BM-row tile of every non-empty expert, which expert it
// belongs to and which rows it covers, so a GEMM block finds its work with one 16-byte
// load and no host synchronization. Entry 0 is a header {total_tiles, BM, E, 0}.
#pragma once
#include <cstdint>

namespace mgg {

struct TileEntry {
  int group;      // expert index
  int row_begin;  // first row (slot) of the tile in the sorted token dimension
  int rows;       // valid rows, 1..BM
  int pad;
};

constexpr int kMaxExperts = 1024;

// Upper bound on the tiles a routing of `total_rows` rows over E experts can need:
// sum_g ceil(c_g / BM) < total_rows / BM + min(E, total_rows).
inline int max_tiles_bound(long long total_rows, int E, int BM) {
  const long long nonempty = total_rows < E ? total_rows : E;
  return static_cast<int>((total_rows + BM - 1) / BM + nonempty);
}

}  // namespace mgg
