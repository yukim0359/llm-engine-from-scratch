#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"

namespace llm {

namespace {

size_t hash_combine(size_t seed, size_t value) noexcept {
    return seed ^ (value + 0x9e3779b9u + (seed << 6) + (seed >> 2));
}

}  // namespace

size_t GemmKeyHash::operator()(const GemmKey& key) const noexcept {
    size_t h = std::hash<int>{}(key.M);
    h = hash_combine(h, std::hash<int>{}(key.N));
    h = hash_combine(h, std::hash<int>{}(key.K));
    h = hash_combine(h, std::hash<int>{}(static_cast<int>(key.dtype)));
    h = hash_combine(h, std::hash<bool>{}(key.has_bias));
    return h;
}

void CudaContext::release() noexcept {
    if (workspace_ != nullptr) {
        cudaFree(workspace_);
        workspace_ = nullptr;
    }
    if (cublas_lt_ != nullptr) {
        cublasLtDestroy(cublas_lt_);
        cublas_lt_ = nullptr;
    }
    if (cublas_ != nullptr) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (stream_ != nullptr) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

CudaContext::CudaContext() {
    try {
        int device = 0;
        check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        check_cuda(cudaDeviceGetAttribute(&max_shared_memory_per_block_,
                                          cudaDevAttrMaxSharedMemoryPerBlock, device),
                   "cudaDeviceGetAttribute MaxSharedMemoryPerBlock");

        cudaMemPool_t pool = nullptr;
        check_cuda(cudaDeviceGetDefaultMemPool(&pool, device), "cudaDeviceGetDefaultMemPool");

        uint64_t threshold = std::numeric_limits<uint64_t>::max();
        check_cuda(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold),
                   "cudaMemPoolSetAttribute");

        check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
        check_cublas(cublasCreate(&cublas_), "cublasCreate");
        check_cublas(cublasSetStream(cublas_, stream_), "cublasSetStream");
        check_cublas(cublasLtCreate(&cublas_lt_), "cublasLtCreate");
        check_cuda(cudaMalloc(&workspace_, workspace_size_), "CudaContext workspace cudaMalloc");
    } catch (...) {
        release();
        throw;
    }
}

CudaContext::~CudaContext() {
    release();
}

const cublasLtMatmulHeuristicResult_t& CudaContext::gemm_heuristic(const GemmKey& key,
                                                                   cublasLtMatmulDesc_t op,
                                                                   cublasLtMatrixLayout_t a,
                                                                   cublasLtMatrixLayout_t b,
                                                                   cublasLtMatrixLayout_t c) {
    if (auto it = gemm_cache_.find(key); it != gemm_cache_.end()) {
        return it->second;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "preference create");

    cublasLtMatmulHeuristicResult_t heuristic{};
    int returned = 0;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    try {
        size_t workspace_limit = workspace_size_;
        check_cublas(
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &workspace_limit, sizeof(workspace_limit)),
            "set workspace limit");
        status = cublasLtMatmulAlgoGetHeuristic(cublas_lt_, op, a, b, c, c, pref, 1, &heuristic,
                                                &returned);
    } catch (...) {
        cublasLtMatmulPreferenceDestroy(pref);
        throw;
    }
    cublasLtMatmulPreferenceDestroy(pref);

    check_cublas(status, "cublasLtMatmulAlgoGetHeuristic");
    if (returned == 0 || heuristic.state != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("no valid cuBLASLt algorithm found");
    }

    auto [it, inserted] = gemm_cache_.emplace(key, heuristic);
    (void)inserted;
    return it->second;
}

CudaContext& get_cuda_context() {
    static thread_local CudaContext ctx;
    return ctx;
}

}  // namespace llm
