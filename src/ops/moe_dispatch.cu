#include <cstdint>
#include <cub/block/block_scan.cuh>
#include <limits>
#include <stdexcept>

#include "llm/core/checked_cast.hpp"
#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

constexpr int kBlockSize = 256;

__global__ void moe_histogram_kernel(const int32_t* __restrict__ expert_ids,
                                     int32_t* __restrict__ expert_counts,
                                     int32_t* __restrict__ local_rank, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int expert = expert_ids[i];
    local_rank[i] = atomicAdd(expert_counts + expert, 1);
}

__global__ void moe_exclusive_scan_kernel(const int32_t* __restrict__ expert_counts,
                                          int32_t* __restrict__ expert_offsets, int experts) {
    using BlockScan = cub::BlockScan<int32_t, kBlockSize>;
    __shared__ BlockScan::TempStorage temp_storage;

    int32_t prefix = 0;
    for (int base = 0; base < experts; base += kBlockSize) {
        const int e = base + threadIdx.x;
        const int32_t count = e < experts ? expert_counts[e] : 0;

        int32_t offset;
        int32_t total;
        BlockScan(temp_storage).ExclusiveSum(count, offset, total);

        if (e < experts) {
            expert_offsets[e] = prefix + offset;
        }
        prefix += total;
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        expert_offsets[experts] = prefix;
    }
}

template <typename T>
__global__ void moe_scatter_kernel(const T* __restrict__ x, const int32_t* __restrict__ expert_ids,
                                   const int32_t* __restrict__ local_rank,
                                   const int32_t* __restrict__ expert_offsets,
                                   T* __restrict__ packed, int32_t* __restrict__ assignment_to_slot,
                                   int K, int row_units) {
    const int assignment = blockIdx.x;
    const int expert = expert_ids[assignment];
    const int slot = expert_offsets[expert] + local_rank[assignment];
    if (threadIdx.x == 0) {
        assignment_to_slot[assignment] = slot;
    }

    const int token = assignment / K;
    const T* src = x + static_cast<int64_t>(token) * row_units;
    T* dst = packed + static_cast<int64_t>(slot) * row_units;
    for (int i = threadIdx.x; i < row_units; i += blockDim.x) {
        dst[i] = src[i];
    }
}

}  // namespace

MoEDispatchResult moe_dispatch(const Tensor& x, const Tensor& expert_ids, int64_t num_experts) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(x, "x");
    require_cuda_contiguous(expert_ids, "expert_ids");
    if (expert_ids.dtype() != DType::INT32) {
        throw std::invalid_argument("expert_ids must be INT32");
    }
    if (x.shape().size() != 2 || expert_ids.shape().size() != 2) {
        throw std::invalid_argument("moe_dispatch expects x[M,C] and expert_ids[M,K]");
    }
    if (num_experts <= 0) {
        throw std::invalid_argument("num_experts must be positive");
    }
    if (x.size(0) != expert_ids.size(0)) {
        throw std::invalid_argument("moe_dispatch row count mismatch");
    }

    const int64_t M = x.size(0);
    const int64_t K = expert_ids.size(1);
    const int64_t C = x.size(1);
    if (K <= 0 || C <= 0) {
        throw std::invalid_argument("moe_dispatch requires positive K and C");
    }
    if (M > 0 && K > std::numeric_limits<int64_t>::max() / M) {
        throw std::overflow_error("moe_dispatch assignment count overflow");
    }

    const int experts = checked_int(num_experts, "num_experts");
    const int assignments = checked_int(M * K, "num_assignments");
    const int hidden = checked_int(C, "C");
    const int top_k = checked_int(K, "K");

    Tensor expert_counts({num_experts}, DType::INT32, Device::Cuda);
    Tensor local_rank({assignments}, DType::INT32, Device::Cuda);
    Tensor expert_offsets({num_experts + 1}, DType::INT32, Device::Cuda);
    Tensor assignment_to_slot({M, K}, DType::INT32, Device::Cuda);
    Tensor packed_x({M * K, C}, x.dtype(), Device::Cuda);

    const cudaStream_t stream = get_cuda_context().stream();
    check_cuda(cudaMemsetAsync(expert_counts.data(), 0,
                               static_cast<size_t>(experts) * sizeof(int32_t), stream),
               "moe_dispatch counts memset");

    if (assignments > 0) {
        const int grid = (assignments + kBlockSize - 1) / kBlockSize;
        moe_histogram_kernel<<<grid, kBlockSize, 0, stream>>>(
            expert_ids.data<int32_t>(), expert_counts.data<int32_t>(), local_rank.data<int32_t>(),
            assignments);
        check_cuda(cudaGetLastError(), "moe_histogram_kernel launch");
    }

    moe_exclusive_scan_kernel<<<1, kBlockSize, 0, stream>>>(
        expert_counts.data<int32_t>(), expert_offsets.data<int32_t>(), experts);
    check_cuda(cudaGetLastError(), "moe_exclusive_scan_kernel launch");

    if (assignments > 0) {
        dispatch_float(x.dtype(), [&]<typename T>() {
            constexpr int kVecSize = static_cast<int>(sizeof(uint4) / sizeof(T));
            const bool vectorizable =
                hidden % kVecSize == 0 &&
                reinterpret_cast<uintptr_t>(x.data()) % alignof(uint4) == 0 &&
                reinterpret_cast<uintptr_t>(packed_x.data()) % alignof(uint4) == 0;
            if (vectorizable) {
                moe_scatter_kernel<uint4><<<assignments, kBlockSize, 0, stream>>>(
                    reinterpret_cast<const uint4*>(x.data()), expert_ids.data<int32_t>(),
                    local_rank.data<int32_t>(), expert_offsets.data<int32_t>(),
                    reinterpret_cast<uint4*>(packed_x.data()), assignment_to_slot.data<int32_t>(),
                    top_k, hidden / kVecSize);
            } else {
                moe_scatter_kernel<T><<<assignments, kBlockSize, 0, stream>>>(
                    x.data<T>(), expert_ids.data<int32_t>(), local_rank.data<int32_t>(),
                    expert_offsets.data<int32_t>(), packed_x.data<T>(),
                    assignment_to_slot.data<int32_t>(), top_k, hidden);
            }
            check_cuda(cudaGetLastError(), "moe_scatter_kernel launch");
        });
    }

    return {std::move(packed_x), std::move(expert_offsets), std::move(assignment_to_slot)};
}

}  // namespace llm
