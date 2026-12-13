#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <unordered_map>

#include "llm/core/types.hpp"

namespace llm {

struct GemmKey {
    int M = 0;
    int N = 0;
    int K = 0;
    DType dtype = DType::FP32;
    bool has_bias = false;

    bool operator==(const GemmKey&) const = default;
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& key) const noexcept;
};

class CudaContext {
public:
    CudaContext();
    ~CudaContext();

    CudaContext(const CudaContext&) = delete;
    CudaContext& operator=(const CudaContext&) = delete;

    cublasHandle_t cublas() const noexcept { return cublas_; }
    cublasLtHandle_t cublas_lt() const noexcept { return cublas_lt_; }
    cudaStream_t stream() const noexcept { return stream_; }

    void* workspace() const noexcept { return workspace_; }
    size_t workspace_size() const noexcept { return workspace_size_; }
    int max_shared_memory_per_block() const noexcept { return max_shared_memory_per_block_; }

    // Cached under fixed compute type / layout / workspace assumptions.
    const cublasLtMatmulHeuristicResult_t& gemm_heuristic(const GemmKey& key,
                                                          cublasLtMatmulDesc_t op,
                                                          cublasLtMatrixLayout_t a,
                                                          cublasLtMatrixLayout_t b,
                                                          cublasLtMatrixLayout_t c);

private:
    void release() noexcept;

    cublasHandle_t cublas_ = nullptr;
    cublasLtHandle_t cublas_lt_ = nullptr;
    cudaStream_t stream_ = nullptr;

    static constexpr size_t workspace_size_ = 64ULL * 1024ULL * 1024ULL;
    void* workspace_ = nullptr;
    int max_shared_memory_per_block_ = 0;

    std::unordered_map<GemmKey, cublasLtMatmulHeuristicResult_t, GemmKeyHash> gemm_cache_;
};

CudaContext& get_cuda_context();

}  // namespace llm
