#include <stdexcept>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/cuda_utils.cuh"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

constexpr int kBlockSize = 256;

template <typename T>
__global__ void causal_mask_kernel(T* scores, size_t numel, size_t Sq, size_t Sk,
                                   size_t query_start) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
         i += stride) {
        const size_t k = i % Sk;
        const size_t q = (i / Sk) % Sq;
        if (k > query_start + q) {
            scores[i] = static_cast<T>(-CUDART_INF_F);
        }
    }
}

}  // namespace

void causal_mask_(Tensor& scores, int64_t query_start) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(scores, "scores");

    if (scores.shape().size() != 4) {
        throw std::invalid_argument("causal_mask_ expects scores[B,Hq,Sq,Sk]");
    }

    const int64_t Sq = scores.size(2);
    const int64_t Sk = scores.size(3);
    if (query_start < 0 || query_start > Sk - Sq) {
        throw std::invalid_argument("causal_mask_ query_start out of range");
    }

    if (scores.numel() == 0) {
        return;
    }

    const size_t numel = scores.numel();
    const dim3 block(static_cast<unsigned>(kBlockSize));
    const dim3 grid(static_cast<unsigned>(elementwise_grid_size(numel, kBlockSize)));

    dispatch_float(scores.dtype(), [&]<typename T>() {
        causal_mask_kernel<T><<<grid, block, 0, get_cuda_context().stream()>>>(
            scores.data<T>(), numel, static_cast<size_t>(Sq), static_cast<size_t>(Sk),
            static_cast<size_t>(query_start));
        check_cuda(cudaGetLastError(), "causal_mask_kernel launch");
    });
}

}  // namespace llm
