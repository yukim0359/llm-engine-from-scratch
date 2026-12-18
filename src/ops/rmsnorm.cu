#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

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

// Generic fallback: K is runtime; loads x twice.
template <typename T>
__global__ void rmsnorm_kernel(const T* __restrict__ x, const T* __restrict__ weight,
                               T* __restrict__ y, size_t M, size_t K, float eps) {
    const size_t row = blockIdx.x;
    if (row >= M) {
        return;
    }

    const T* x_row = x + row * K;
    T* y_row = y + row * K;

    float sum = 0.f;
    for (size_t i = threadIdx.x; i < K; i += blockDim.x) {
        const float v = static_cast<float>(x_row[i]);
        sum += v * v;
    }
    sum = block_reduce_sum<kBlockSize>(sum);
    const float r = rsqrtf(sum / static_cast<float>(K) + eps);

    for (size_t i = threadIdx.x; i < K; i += blockDim.x) {
        const float v = static_cast<float>(x_row[i]);
        const float w = static_cast<float>(weight[i]);
        y_row[i] = static_cast<T>(v * r * w);
    }
}

template <typename T>
__global__ void add_rmsnorm_kernel(const T* __restrict__ x, const T* __restrict__ y,
                                   const T* __restrict__ weight, T* __restrict__ residual,
                                   T* __restrict__ normalized, size_t M, size_t K, float eps) {
    const size_t row = blockIdx.x;
    if (row >= M) {
        return;
    }

    const T* x_row = x + row * K;
    const T* y_row = y + row * K;
    T* r_row = residual + row * K;
    T* n_row = normalized + row * K;

    float sum = 0.f;
    for (size_t i = threadIdx.x; i < K; i += blockDim.x) {
        const T residual_value =
            static_cast<T>(static_cast<float>(x_row[i]) + static_cast<float>(y_row[i]));
        r_row[i] = residual_value;
        const float r = static_cast<float>(residual_value);
        sum += r * r;
    }
    sum = block_reduce_sum<kBlockSize>(sum);
    const float inv = rsqrtf(sum / static_cast<float>(K) + eps);

    for (size_t i = threadIdx.x; i < K; i += blockDim.x) {
        const float v = static_cast<float>(r_row[i]);
        const float w = static_cast<float>(weight[i]);
        n_row[i] = static_cast<T>(v * inv * w);
    }
}

// 128-bit vector. BF16/FP16 hold 8 elements, FP32 holds 4.
template <typename T>
struct alignas(16) Vec16 {
    static constexpr int n = 16 / sizeof(T);
    T v[n];
};

template <typename T>
__device__ Vec16<T> load16(const T* p) {
    uint4 raw = *reinterpret_cast<const uint4*>(p);
    Vec16<T> out;
    memcpy(&out, &raw, sizeof(raw));
    return out;
}

template <typename T>
__device__ void store16(T* p, Vec16<T> value) {
    uint4 raw;
    memcpy(&raw, &value, sizeof(raw));
    *reinterpret_cast<uint4*>(p) = raw;
}

// Specialized: register-cached 128-bit loads, compile-time K/BlockSize, unrolled loops.
// Each thread owns VecSize consecutive elements so a warp stays coalesced.
template <typename T, int K, int BlockSize, bool FuseAdd>
__global__ void rmsnorm_fixed_kernel(const T* __restrict__ x, const T* __restrict__ y,
                                     const T* __restrict__ weight, T* __restrict__ residual,
                                     T* __restrict__ normalized, float eps) {
    static_assert(sizeof(T) == 2 || sizeof(T) == 4, "vectorized RMSNorm supports fp16/bf16/fp32");
    static_assert(BlockSize % 32 == 0, "BlockSize must be a multiple of warp size");

    constexpr int kVecSize = Vec16<T>::n;
    static_assert(K % (BlockSize * kVecSize) == 0,
                  "K must be divisible by block size * vector width");

    constexpr int kVecsPerThread = K / (BlockSize * kVecSize);
    const size_t offset = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(K);

    float values[kVecsPerThread * kVecSize];
    float sum = 0.f;

#pragma unroll
    for (int j = 0; j < kVecsPerThread; ++j) {
        const int i = (j * BlockSize + threadIdx.x) * kVecSize;
        const Vec16<T> xv = load16(x + offset + static_cast<size_t>(i));
        Vec16<T> yv;
        Vec16<T> rv;
        if constexpr (FuseAdd) {
            yv = load16(y + offset + static_cast<size_t>(i));
        }

#pragma unroll
        for (int e = 0; e < kVecSize; ++e) {
            float v = static_cast<float>(xv.v[e]);
            if constexpr (FuseAdd) {
                v += static_cast<float>(yv.v[e]);
                // Preserve the original residual rounding.
                const T r = static_cast<T>(v);
                rv.v[e] = r;
                v = static_cast<float>(r);
            }
            values[j * kVecSize + e] = v;
            sum += v * v;
        }
        if constexpr (FuseAdd) {
            store16(residual + offset + static_cast<size_t>(i), rv);
        }
    }

    sum = block_reduce_sum<BlockSize>(sum);
    const float inv = rsqrtf(sum / static_cast<float>(K) + eps);

#pragma unroll
    for (int j = 0; j < kVecsPerThread; ++j) {
        const int i = (j * BlockSize + threadIdx.x) * kVecSize;
        const Vec16<T> wv = load16(weight + static_cast<size_t>(i));
        Vec16<T> out;
#pragma unroll
        for (int e = 0; e < kVecSize; ++e) {
            out.v[e] = static_cast<T>(values[j * kVecSize + e] * inv * static_cast<float>(wv.v[e]));
        }
        store16(normalized + offset + static_cast<size_t>(i), out);
    }
}

template <typename T, int K, int BlockSize, bool FuseAdd>
void launch_rmsnorm_fixed(const T* x, const T* y, const T* weight, T* residual, T* normalized,
                          int M, float eps, cudaStream_t stream) {
    rmsnorm_fixed_kernel<T, K, BlockSize, FuseAdd>
        <<<M, BlockSize, 0, stream>>>(x, y, weight, residual, normalized, eps);
}

bool aligned16(const void* p) {
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

template <typename T, bool FuseAdd>
void launch_rmsnorm(const T* x, const T* y, const T* weight, T* residual, T* normalized, int M,
                    size_t K, float eps, cudaStream_t stream) {
    // Default specialized block size; swap BlockSize here to A/B test (128/256/512/1024).
    constexpr int kSpecializedBlockSize = 256;

    // ld.global.v4 needs a 16-byte-aligned address. These K are multiples of the
    // 16-byte vector, so an aligned base keeps every row aligned.
    bool aligned = aligned16(x) && aligned16(weight) && aligned16(normalized);
    if constexpr (FuseAdd) {
        aligned = aligned && aligned16(y) && aligned16(residual);
    }

    if (aligned && K == 2048) {
        launch_rmsnorm_fixed<T, 2048, kSpecializedBlockSize, FuseAdd>(x, y, weight, residual,
                                                                      normalized, M, eps, stream);
    } else if (aligned && K == 4096) {
        launch_rmsnorm_fixed<T, 4096, kSpecializedBlockSize, FuseAdd>(x, y, weight, residual,
                                                                      normalized, M, eps, stream);
    } else if (aligned && K == 5120) {
        // 256 threads times 8 BF16 is 2048, which does not divide 5120.
        launch_rmsnorm_fixed<T, 5120, 128, FuseAdd>(x, y, weight, residual, normalized, M, eps,
                                                    stream);
    } else if constexpr (FuseAdd) {
        add_rmsnorm_kernel<T><<<M, kBlockSize, 0, stream>>>(x, y, weight, residual, normalized,
                                                            static_cast<size_t>(M), K, eps);
    } else {
        rmsnorm_kernel<T>
            <<<M, kBlockSize, 0, stream>>>(x, weight, normalized, static_cast<size_t>(M), K, eps);
    }
}

void validate_rmsnorm_args(const Tensor& x, const Tensor& weight, float eps) {
    if (!std::isfinite(eps) || eps <= 0.f) {
        throw std::invalid_argument("eps must be finite and positive");
    }

    require_cuda_contiguous_floating(x, "x");
    require_cuda_contiguous_floating(weight, "weight");

    if (x.dtype() != weight.dtype()) {
        throw std::invalid_argument("dtype mismatch");
    }
    if (x.shape().empty() || weight.shape().size() != 1) {
        throw std::invalid_argument("rmsnorm expects x[...,K] and weight[K]");
    }

    const int64_t K64 = x.shape().back();
    if (weight.size(0) != K64) {
        throw std::invalid_argument("weight K does not match x K");
    }
    if (K64 == 0) {
        throw std::invalid_argument("rmsnorm requires K > 0");
    }
}

}  // namespace

Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps) {
    LLM_PROFILE_FUNCTION();

    validate_rmsnorm_args(x, weight, eps);

    const int64_t K64 = x.shape().back();
    const size_t rows = x.numel() / static_cast<size_t>(K64);
    if (rows > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("M does not fit in int");
    }

    const int M = static_cast<int>(rows);
    const size_t K = static_cast<size_t>(K64);
    const DType dtype = x.dtype();

    Tensor out(x.shape(), dtype, Device::Cuda);
    if (M == 0) {
        return out;
    }

    dispatch_float(dtype, [&]<typename T>() {
        launch_rmsnorm<T, false>(x.data<T>(), nullptr, weight.data<T>(), nullptr, out.data<T>(), M,
                                 K, eps, get_cuda_context().stream());
        check_cuda(cudaGetLastError(), "rmsnorm_kernel launch");
    });

    return out;
}

std::pair<Tensor, Tensor> add_rmsnorm(const Tensor& x, const Tensor& y, const Tensor& weight,
                                      float eps) {
    LLM_PROFILE_FUNCTION();

    validate_rmsnorm_args(x, weight, eps);
    require_cuda_contiguous_floating(y, "y");

    if (x.dtype() != y.dtype()) {
        throw std::invalid_argument("dtype mismatch");
    }
    if (x.shape() != y.shape()) {
        throw std::invalid_argument("shape mismatch");
    }

    const int64_t K64 = x.shape().back();
    const size_t rows = x.numel() / static_cast<size_t>(K64);
    if (rows > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("M does not fit in int");
    }

    const int M = static_cast<int>(rows);
    const size_t K = static_cast<size_t>(K64);
    const DType dtype = x.dtype();

    Tensor residual(x.shape(), dtype, Device::Cuda);
    Tensor normalized(x.shape(), dtype, Device::Cuda);
    if (M == 0) {
        return {std::move(residual), std::move(normalized)};
    }

    dispatch_float(dtype, [&]<typename T>() {
        launch_rmsnorm<T, true>(x.data<T>(), y.data<T>(), weight.data<T>(), residual.data<T>(),
                                normalized.data<T>(), M, K, eps, get_cuda_context().stream());
        check_cuda(cudaGetLastError(), "add_rmsnorm_kernel launch");
    });

    return {std::move(residual), std::move(normalized)};
}

}  // namespace llm
