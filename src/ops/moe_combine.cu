#include <limits>
#include <stdexcept>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/cuda/cuda_utils.cuh"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

constexpr int kBlockSize = 256;

template <typename T, bool Grouped>
__global__ void moe_combine_kernel(const T* __restrict__ expert_out, const T* __restrict__ weights,
                                   const int32_t* __restrict__ assignment_to_slot,
                                   T* __restrict__ out, int64_t M, int64_t K, int64_t C) {
    const int64_t total = M * C;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += stride) {
        const int64_t m = idx / C;
        const int64_t c = idx - m * C;
        const int64_t base = m * K;

        float acc = 0.f;
        for (int64_t k = 0; k < K; ++k) {
            const int64_t assignment = base + k;
            int64_t slot = assignment;
            if constexpr (Grouped) {
                slot = assignment_to_slot[assignment];
            }
            acc += static_cast<float>(weights[assignment]) *
                   static_cast<float>(expert_out[slot * C + c]);
        }
        out[idx] = static_cast<T>(acc);
    }
}

}  // namespace

Tensor moe_combine(const Tensor& expert_out, const Tensor& weights) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(expert_out, "expert_out");
    require_cuda_contiguous_floating(weights, "weights");
    if (expert_out.dtype() != weights.dtype()) {
        throw std::invalid_argument("dtype mismatch");
    }
    if (expert_out.shape().size() != 3 || weights.shape().size() != 2) {
        throw std::invalid_argument("moe_combine expects expert_out[M,K,C] and weights[M,K]");
    }
    if (expert_out.size(0) != weights.size(0) || expert_out.size(1) != weights.size(1)) {
        throw std::invalid_argument("moe_combine shape mismatch");
    }

    const int64_t M = expert_out.size(0);
    const int64_t K = expert_out.size(1);
    const int64_t C = expert_out.size(2);
    if (K <= 0 || C <= 0) {
        throw std::invalid_argument("moe_combine requires positive K and C");
    }
    if (M > 0 && C > std::numeric_limits<int64_t>::max() / M) {
        throw std::overflow_error("moe_combine size overflow");
    }

    Tensor out({M, C}, expert_out.dtype(), Device::Cuda);
    if (M == 0) {
        return out;
    }

    dispatch_float(expert_out.dtype(), [&]<typename T>() {
        moe_combine_kernel<T, false>
            <<<elementwise_grid_size(static_cast<size_t>(M * C), kBlockSize), kBlockSize, 0,
               get_cuda_context().stream()>>>(expert_out.data<T>(), weights.data<T>(), nullptr,
                                              out.data<T>(), M, K, C);
        check_cuda(cudaGetLastError(), "moe_combine_kernel launch");
    });
    return out;
}

Tensor grouped_moe_combine(const Tensor& expert_out, const Tensor& weights,
                           const Tensor& assignment_to_slot) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(expert_out, "expert_out");
    require_cuda_contiguous_floating(weights, "weights");
    require_cuda_contiguous(assignment_to_slot, "assignment_to_slot");
    if (expert_out.dtype() != weights.dtype()) {
        throw std::invalid_argument("dtype mismatch");
    }
    if (assignment_to_slot.dtype() != DType::INT32) {
        throw std::invalid_argument("assignment_to_slot must be INT32");
    }
    if (expert_out.shape().size() != 2 || weights.shape().size() != 2 ||
        assignment_to_slot.shape().size() != 2) {
        throw std::invalid_argument(
            "grouped_moe_combine expects expert_out[A,C], weights[M,K], assignment_to_slot[M,K]");
    }
    if (weights.size(0) != assignment_to_slot.size(0) ||
        weights.size(1) != assignment_to_slot.size(1)) {
        throw std::invalid_argument("grouped_moe_combine shape mismatch");
    }

    const int64_t M = weights.size(0);
    const int64_t K = weights.size(1);
    const int64_t C = expert_out.size(1);
    if (K <= 0 || C <= 0) {
        throw std::invalid_argument("grouped_moe_combine requires positive K and C");
    }
    if (M > 0 && (K > std::numeric_limits<int64_t>::max() / M ||
                  C > std::numeric_limits<int64_t>::max() / M)) {
        throw std::overflow_error("grouped_moe_combine size overflow");
    }
    if (expert_out.size(0) != M * K) {
        throw std::invalid_argument("grouped_moe_combine row count mismatch");
    }

    Tensor out({M, C}, expert_out.dtype(), Device::Cuda);
    if (M == 0) {
        return out;
    }

    dispatch_float(expert_out.dtype(), [&]<typename T>() {
        moe_combine_kernel<T, true><<<elementwise_grid_size(static_cast<size_t>(M * C), kBlockSize),
                                      kBlockSize, 0, get_cuda_context().stream()>>>(
            expert_out.data<T>(), weights.data<T>(), assignment_to_slot.data<int32_t>(),
            out.data<T>(), M, K, C);
        check_cuda(cudaGetLastError(), "moe_combine_kernel launch");
    });
    return out;
}

}  // namespace llm
