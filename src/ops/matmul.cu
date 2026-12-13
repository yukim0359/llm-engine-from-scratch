#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/cuda_dtype.hpp"
#include "llm/core/profiler.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

int checked_int(int64_t value, const char* name) {
    if (value < 0 || value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string(name) + " does not fit in int");
    }
    return static_cast<int>(value);
}

}  // namespace

Tensor matmul(const Tensor& a, const Tensor& b, bool transpose_a, bool transpose_b, float alpha) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(a, "a");
    require_cuda_contiguous_floating(b, "b");

    if (a.dtype() != b.dtype()) {
        throw std::invalid_argument("dtype mismatch");
    }
    if (a.shape().size() < 2 || b.shape().size() < 2) {
        throw std::invalid_argument("matmul expects rank >= 2");
    }
    if (a.shape().size() != b.shape().size()) {
        throw std::invalid_argument("matmul rank mismatch");
    }

    const size_t rank = a.shape().size();
    for (size_t i = 0; i + 2 < rank; ++i) {
        if (a.size(static_cast<int>(i)) != b.size(static_cast<int>(i))) {
            throw std::invalid_argument("matmul batch dimensions must match");
        }
    }

    const int a_rows = checked_int(a.size(static_cast<int>(rank - 2)), "a_rows");
    const int a_cols = checked_int(a.size(static_cast<int>(rank - 1)), "a_cols");
    const int b_rows = checked_int(b.size(static_cast<int>(rank - 2)), "b_rows");
    const int b_cols = checked_int(b.size(static_cast<int>(rank - 1)), "b_cols");

    const int M = transpose_a ? a_cols : a_rows;
    const int K = transpose_a ? a_rows : a_cols;
    const int Kb = transpose_b ? b_cols : b_rows;
    const int N = transpose_b ? b_rows : b_cols;

    if (K != Kb) {
        throw std::invalid_argument("matmul K mismatch");
    }
    // TODO: support K == 0 (empty reduction -> zeros without GEMM).
    if (K == 0) {
        throw std::invalid_argument("matmul requires K > 0");
    }

    auto output_shape = a.shape();
    output_shape[rank - 2] = M;
    output_shape[rank - 1] = N;
    Tensor out(std::move(output_shape), a.dtype(), Device::Cuda);

    if (out.numel() == 0) {
        return out;
    }

    // M, K > 0 here (K==0 rejected; M==0 => empty out).
    const size_t batch = a.numel() / (static_cast<size_t>(M) * static_cast<size_t>(K));
    if (batch > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("batch_count does not fit in int");
    }
    const int batch_count = static_cast<int>(batch);

    const auto op_a = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const auto op_b = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const long long stride_a = 1LL * a_rows * a_cols;
    const long long stride_b = 1LL * b_rows * b_cols;
    const long long stride_c = 1LL * M * N;

    const float beta = 0.f;
    const cudaDataType_t dtype = to_cuda_dtype(a.dtype());

    // Row-major C = A @ B  <=>  C^T = B^T @ A^T in column-major, so swap A/B.
    check_cublas(cublasGemmStridedBatchedEx(
                     get_cuda_context().cublas(), op_b, op_a, N, M, K, &alpha, b.data(), dtype,
                     b_cols, stride_b, a.data(), dtype, a_cols, stride_a, &beta, out.data(), dtype,
                     N, stride_c, batch_count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "cublasGemmStridedBatchedEx");

    return out;
}

}  // namespace llm
