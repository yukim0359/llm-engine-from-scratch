#include <limits>
#include <stdexcept>
#include <string>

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

struct LtMatmulGuard {
    LtMatmulGuard() = default;

    LtMatmulGuard(const LtMatmulGuard&) = delete;
    LtMatmulGuard& operator=(const LtMatmulGuard&) = delete;

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;

    ~LtMatmulGuard() {
        if (c != nullptr) {
            cublasLtMatrixLayoutDestroy(c);
        }
        if (b != nullptr) {
            cublasLtMatrixLayoutDestroy(b);
        }
        if (a != nullptr) {
            cublasLtMatrixLayoutDestroy(a);
        }
        if (op != nullptr) {
            cublasLtMatmulDescDestroy(op);
        }
    }
};

void linear_gemm_lt(Tensor& y, const Tensor& x, const Tensor& weight, const Tensor* bias, int M,
                    int N, int K, DType dtype, cudaStream_t stream) {
    const cudaDataType_t cuda_dtype = to_cuda_dtype(dtype);
    auto& ctx = get_cuda_context();
    const cublasLtHandle_t lt = ctx.cublas_lt();

    LtMatmulGuard g;
    check_cublas(cublasLtMatmulDescCreate(&g.op, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                 "cublasLtMatmulDescCreate");

    const cublasOperation_t transa = CUBLAS_OP_T;
    const cublasOperation_t transb = CUBLAS_OP_N;
    check_cublas(
        cublasLtMatmulDescSetAttribute(g.op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)),
        "set TRANSA");
    check_cublas(
        cublasLtMatmulDescSetAttribute(g.op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)),
        "set TRANSB");

    if (bias != nullptr) {
        const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        const void* bias_ptr = bias->data();
        check_cublas(cublasLtMatmulDescSetAttribute(g.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                                                    sizeof(epilogue)),
                     "set EPILOGUE");
        check_cublas(cublasLtMatmulDescSetAttribute(g.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                    &bias_ptr, sizeof(bias_ptr)),
                     "set BIAS_POINTER");
    }

    // Same geometry as the previous GemmEx call: CM view of row-major y = x @ W^T.
    // A=weight (K x N CM), OP_T; B=x (K x M CM), OP_N; C=y (N x M CM).
    check_cublas(cublasLtMatrixLayoutCreate(&g.a, cuda_dtype, K, N, K), "layout A");
    check_cublas(cublasLtMatrixLayoutCreate(&g.b, cuda_dtype, K, M, K), "layout B");
    check_cublas(cublasLtMatrixLayoutCreate(&g.c, cuda_dtype, N, M, N), "layout C");

    const GemmKey key{M, N, K, dtype, bias != nullptr};
    const cublasLtMatmulHeuristicResult_t& heuristic = ctx.gemm_heuristic(key, g.op, g.a, g.b, g.c);

    const float alpha = 1.f;
    const float beta = 0.f;
    check_cublas(cublasLtMatmul(lt, g.op, &alpha, weight.data(), g.a, x.data(), g.b, &beta,
                                y.data(), g.c, y.data(), g.c, &heuristic.algo, ctx.workspace(),
                                ctx.workspace_size(), stream),
                 "cublasLtMatmul");
}

}  // namespace

Tensor linear(const Tensor& x, const Tensor& weight, const Tensor* bias) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(x, "x");
    require_cuda_contiguous_floating(weight, "weight");

    if (x.dtype() != weight.dtype()) {
        throw std::invalid_argument("dtype mismatch");
    }
    if (x.shape().empty() || weight.shape().size() != 2) {
        throw std::invalid_argument("linear expects x[...,K] and weight[N,K]");
    }

    const int64_t K64 = x.shape().back();
    const int64_t N64 = weight.size(0);
    if (weight.size(1) != K64) {
        throw std::invalid_argument("weight K does not match x K");
    }

    // TODO: support K == 0 (empty reduction: zeros, optional bias without GEMM).
    if (K64 == 0) {
        throw std::invalid_argument("linear requires K > 0");
    }

    const size_t rows = x.numel() / static_cast<size_t>(K64);
    if (rows > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("M does not fit in int");
    }

    const int M = static_cast<int>(rows);
    const int K = checked_int(K64, "K");
    const int N = checked_int(N64, "N");

    if (bias != nullptr) {
        require_cuda_contiguous_floating(*bias, "bias");
        if (bias->dtype() != x.dtype()) {
            throw std::invalid_argument("dtype mismatch");
        }
        if (bias->shape().size() != 1 || bias->size(0) != N64) {
            throw std::invalid_argument("bias must have shape [N]");
        }
    }

    const DType dtype = x.dtype();
    auto output_shape = x.shape();
    output_shape.back() = N64;
    Tensor y(std::move(output_shape), dtype, Device::Cuda);
    if (M == 0 || N == 0) {
        return y;
    }

    auto& ctx = get_cuda_context();
    // TODO: optional CUBLAS_COMPUTE_32F_FAST_TF32 for FP32 on Hopper.
    linear_gemm_lt(y, x, weight, bias, M, N, K, dtype, ctx.stream());
    return y;
}

}  // namespace llm
