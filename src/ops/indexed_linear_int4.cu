#include <cstdint>
#include <limits>
#include <stdexcept>

#include "llm/core/checked_cast.hpp"
#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/cuda/cuda_utils.cuh"
#include "llm/cuda/int4_gemv.cuh"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpSize = cuda::kInt4WarpSize;
constexpr int kWarpsPerBlock = kBlockSize / kWarpSize;

static_assert(kBlockSize % kWarpSize == 0);

// One warp owns one output feature of one assignment.
template <typename T, typename TScale>
__global__ void int4_indexed_gemv_kernel(const T* __restrict__ x,
                                         const int32_t* __restrict__ packed,
                                         const TScale* __restrict__ scales,
                                         const int32_t* __restrict__ indices, T* __restrict__ out,
                                         int64_t num_assignments, int64_t N, int64_t packs,
                                         int64_t top_k, bool broadcast) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    const int64_t total_warps = num_assignments * N;
    if (global_warp >= total_warps) {
        return;
    }

    const int64_t assignment = global_warp / N;
    const int64_t n = global_warp % N;
    const int64_t expert = indices[assignment];
    const int64_t groups = packs / cuda::kInt4WordsPerGroup;
    const int32_t* weight_row = packed + (expert * N + n) * packs;
    const TScale* scale_row = scales + (expert * N + n) * groups;
    const int64_t row = broadcast ? assignment / top_k : assignment;
    const T* x_row = x + row * packs * kInt4ValuesPerWord;

    const float acc = cuda::int4_row_dot(x_row, weight_row, scale_row, packs);
    if (lane == 0) {
        out[assignment * N + n] = static_cast<T>(acc);
    }
}

}  // namespace

Tensor indexed_linear(const Tensor& x, const Int4Weight& weights, const Tensor& indices) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(x, "x");
    require_int4_weight(weights, "weights");
    require_cuda_contiguous(indices, "indices");

    if (indices.dtype() != DType::INT32) {
        throw std::invalid_argument("indices must be INT32");
    }
    if (x.dtype() != DType::FP16 && x.dtype() != DType::BF16) {
        throw std::invalid_argument("indexed_linear int4 requires FP16 or BF16");
    }
    if (weights.packed.shape().size() != 3 || indices.shape().size() != 2) {
        throw std::invalid_argument("indexed_linear expects weights[E,N,C] and indices[M,K]");
    }

    const int rank = static_cast<int>(x.shape().size());
    const int64_t M64 = indices.size(0);
    const int64_t top_k = indices.size(1);
    if (rank == 2) {
        if (x.size(0) != M64) {
            throw std::invalid_argument("indexed_linear expects x[M,C]");
        }
    } else if (rank == 3) {
        if (x.size(0) != M64 || x.size(1) != top_k) {
            throw std::invalid_argument("indexed_linear expects x[M,K,C]");
        }
    } else {
        throw std::invalid_argument("indexed_linear expects x[M,C] or x[M,K,C]");
    }

    const int64_t E64 = weights.packed.size(0);
    const int64_t N64 = weights.packed.size(1);
    const int64_t packs = weights.packed.size(2);
    const int64_t C64 = packs * kInt4ValuesPerWord;
    if (x.shape().back() != C64) {
        throw std::invalid_argument("weight C does not match x C");
    }
    if (top_k <= 0 || E64 <= 0 || N64 <= 0 || C64 <= 0) {
        throw std::invalid_argument("indexed_linear requires positive K, E, N, and C");
    }
    if (M64 > 0 && top_k > std::numeric_limits<int64_t>::max() / M64) {
        throw std::overflow_error("indexed_linear assignment count overflow");
    }

    const int64_t num_assignments = M64 * top_k;
    if (num_assignments > 0 && N64 > std::numeric_limits<int64_t>::max() / num_assignments) {
        throw std::overflow_error("indexed_linear output size overflow");
    }

    Tensor out({M64, top_k, N64}, x.dtype(), Device::Cuda);
    if (num_assignments == 0) {
        return out;
    }

    const auto address = reinterpret_cast<uintptr_t>(x.data());
    if (address % static_cast<uintptr_t>(kVectorBytes) != 0) {
        throw std::invalid_argument("int4 indexed gemv x is not 16-byte aligned");
    }

    const int64_t total_warps = num_assignments * N64;
    const int grid =
        checked_int((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock, "int4 indexed gemv grid");
    const bool broadcast = rank == 2;
    cudaStream_t stream = get_cuda_context().stream();
    auto launch = [&]<typename T>() {
        dispatch_float(weights.scales.dtype(), [&]<typename TScale>() {
            int4_indexed_gemv_kernel<T, TScale><<<grid, kBlockSize, 0, stream>>>(
                x.data<T>(), weights.packed.data<int32_t>(), weights.scales.data<TScale>(),
                indices.data<int32_t>(), out.data<T>(), num_assignments, N64, packs, top_k,
                broadcast);
            check_cuda(cudaGetLastError(), "int4 indexed gemv launch");
        });
    };
    if (x.dtype() == DType::FP16) {
        launch.template operator()<__half>();
    } else {
        launch.template operator()<__nv_bfloat16>();
    }
    return out;
}

}  // namespace llm
