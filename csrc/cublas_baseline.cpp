// Benchmark baseline only: cuBLAS's own grouped GEMM (cublasGemmGroupedBatchedEx, cuBLAS >= 12.5) on the same
// row-major problems. Needs host-side counts (one group per non-empty expert) and device arrays of
// pointers, which the caller builds once outside the timed region.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <torch/extension.h>

#include <vector>

namespace mgg {

bool cublas_grouped_available() {
#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 5))
  return true;
#else
  return false;
#endif
}

// out[rows of g] = a[rows of g] @ w[g].T for the non-empty experts. `ptrs` is an int64 CUDA tensor [3, G]
// holding the device addresses of each group's A rows, W and C rows (G = number of non-empty groups).
void cublas_grouped(const std::vector<int64_t>& counts, int64_t N, int64_t K, const torch::Tensor& ptrs) {
#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 5))
  TORCH_CHECK(ptrs.is_cuda() && ptrs.scalar_type() == torch::kInt64 && ptrs.dim() == 2 && ptrs.size(0) == 3,
              "ptrs must be an int64 CUDA tensor [3, G]");
  std::vector<int> m, n, k, lda, ldb, ldc, gs;
  for (int64_t c : counts) {
    if (c == 0) continue;
    // Row-major C[c, N] = A[c, K] W[N, K]^T  ==  column-major C^T[N, c] = W^T-view[N, K] A^T-view[K, c].
    m.push_back(static_cast<int>(N));
    n.push_back(static_cast<int>(c));
    k.push_back(static_cast<int>(K));
    lda.push_back(static_cast<int>(K));
    ldb.push_back(static_cast<int>(K));
    ldc.push_back(static_cast<int>(N));
    gs.push_back(1);
  }
  const int G = static_cast<int>(m.size());
  TORCH_CHECK(ptrs.size(1) == G, "ptrs has ", ptrs.size(1), " groups but counts has ", G, " non-empty experts");
  if (G == 0) return;
  std::vector<cublasOperation_t> ta(G, CUBLAS_OP_T), tb(G, CUBLAS_OP_N);
  std::vector<float> alpha(G, 1.f), beta(G, 0.f);
  const c10::cuda::CUDAGuard guard(ptrs.device());
  const int64_t* p = ptrs.data_ptr<int64_t>();
  // Aarray (first operand of the column-major product) is W; Barray is the activations.
  auto st = cublasGemmGroupedBatchedEx(
      at::cuda::getCurrentCUDABlasHandle(), ta.data(), tb.data(), m.data(), n.data(), k.data(), alpha.data(),
      reinterpret_cast<const void* const*>(p + G), CUDA_R_16F, lda.data(), reinterpret_cast<const void* const*>(p),
      CUDA_R_16F, ldb.data(), beta.data(), reinterpret_cast<void* const*>(p + 2 * G), CUDA_R_16F, ldc.data(), G,
      gs.data(), CUBLAS_COMPUTE_32F);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmGroupedBatchedEx failed with status ", static_cast<int>(st));
#else
  TORCH_CHECK(false, "this cuBLAS has no cublasGemmGroupedBatchedEx");
#endif
}

}  // namespace mgg
