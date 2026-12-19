#include <limits>
#include <stdexcept>

#include "llm/core/checked_cast.hpp"
#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/cuda_dtype.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

// Assignment i = m * K + k reads x at m * token_stride + k * assignment_stride.
// Rank-2 x broadcasts across K, so assignment_stride is 0.
template <typename T>
__global__ void fill_indexed_ptrs(const T* __restrict__ x, const T* __restrict__ weights,
                                  const int32_t* __restrict__ indices, T* __restrict__ out,
                                  const T** __restrict__ weight_ptrs,
                                  const T** __restrict__ input_ptrs, T** __restrict__ output_ptrs,
                                  int64_t num_assignments, int K, int N, int C,
                                  int64_t token_stride, int64_t assignment_stride) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_assignments) {
        return;
    }

    const int32_t expert = indices[i];
    const int64_t m = i / K;
    const int64_t k = i % K;
    weight_ptrs[i] = weights + static_cast<int64_t>(expert) * N * C;
    input_ptrs[i] = x + m * token_stride + k * assignment_stride;
    output_ptrs[i] = out + i * N;
}

}  // namespace

Tensor indexed_linear(const Tensor& x, const Tensor& weights, const Tensor& indices) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(x, "x");
    require_cuda_contiguous_floating(weights, "weights");
    require_cuda_contiguous(indices, "indices");

    if (indices.dtype() != DType::INT32) {
        throw std::invalid_argument("indices must be INT32");
    }
    if (x.dtype() != weights.dtype()) {
        throw std::invalid_argument("dtype mismatch");
    }
    if (weights.shape().size() != 3 || indices.shape().size() != 2) {
        throw std::invalid_argument("indexed_linear expects weights[E,N,C] and indices[M,K]");
    }

    const int rank = static_cast<int>(x.shape().size());
    const int64_t M64 = indices.size(0);
    const int64_t K64 = indices.size(1);
    if (rank == 2) {
        if (x.size(0) != M64) {
            throw std::invalid_argument("indexed_linear expects x[M,C]");
        }
    } else if (rank == 3) {
        if (x.size(0) != M64 || x.size(1) != K64) {
            throw std::invalid_argument("indexed_linear expects x[M,K,C]");
        }
    } else {
        throw std::invalid_argument("indexed_linear expects x[M,C] or x[M,K,C]");
    }
    const int64_t E64 = weights.size(0);
    const int64_t N64 = weights.size(1);
    const int64_t C64 = weights.size(2);
    if (x.size(rank - 1) != C64) {
        throw std::invalid_argument("weight C does not match x C");
    }
    if (K64 <= 0 || E64 <= 0 || N64 <= 0 || C64 <= 0) {
        throw std::invalid_argument("indexed_linear requires positive K, E, N, and C");
    }
    if (M64 > 0 && K64 > std::numeric_limits<int64_t>::max() / M64) {
        throw std::overflow_error("indexed_linear assignment count overflow");
    }

    const int64_t num_assignments64 = M64 * K64;
    const int num_assignments = checked_int(num_assignments64, "num_assignments");
    const int K = checked_int(K64, "K");
    const int N = checked_int(N64, "N");
    const int C = checked_int(C64, "C");

    Tensor out({M64, K64, N64}, x.dtype(), Device::Cuda);
    if (num_assignments == 0) {
        return out;
    }

    static_assert(sizeof(void*) == sizeof(int64_t));
    Tensor ptrs({3, num_assignments}, DType::INT64, Device::Cuda);
    auto* weight_ptrs = ptrs.data<int64_t>();
    auto* input_ptrs = weight_ptrs + num_assignments;
    auto* output_ptrs = input_ptrs + num_assignments;

    const cudaStream_t stream = get_cuda_context().stream();

    constexpr int kBlockSize = 256;
    const int grid =
        static_cast<int>((static_cast<size_t>(num_assignments) + kBlockSize - 1) / kBlockSize);

    const int64_t token_stride = static_cast<int64_t>(x.stride(0));
    const int64_t assignment_stride = rank == 2 ? 0 : static_cast<int64_t>(x.stride(1));

    dispatch_float(x.dtype(), [&]<typename T>() {
        fill_indexed_ptrs<T><<<grid, kBlockSize, 0, stream>>>(
            x.data<T>(), weights.data<T>(), indices.data<int32_t>(), out.data<T>(),
            reinterpret_cast<const T**>(weight_ptrs), reinterpret_cast<const T**>(input_ptrs),
            reinterpret_cast<T**>(output_ptrs), num_assignments, K, N, C, token_stride,
            assignment_stride);
        check_cuda(cudaGetLastError(), "fill_indexed_ptrs launch");
    });

    // Row-major y = W @ x is column-major C[N,1] = W_cm^T @ x_cm.
    // Stored weight [N, C] is column-major [C, N].
    // Large token counts use grouped_linear. This path is one GEMM per assignment.
    const float alpha = 1.f;
    const float beta = 0.f;
    const cudaDataType_t dtype = to_cuda_dtype(x.dtype());
    check_cublas(
        cublasGemmBatchedEx(get_cuda_context().cublas(), CUBLAS_OP_T, CUBLAS_OP_N, N, 1, C, &alpha,
                            reinterpret_cast<const void* const*>(weight_ptrs), dtype, C,
                            reinterpret_cast<const void* const*>(input_ptrs), dtype, C, &beta,
                            reinterpret_cast<void* const*>(output_ptrs), dtype, N, num_assignments,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
        "cublasGemmBatchedEx");
    return out;
}

}  // namespace llm
