#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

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

// TODO: optimize later — cache x in registers (currently loaded twice), vectorized
// load/store, and better SM use when M is small (e.g. decode M==1).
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

    const size_t M = rows;
    const size_t K = static_cast<size_t>(K64);
    const DType dtype = x.dtype();

    Tensor out(x.shape(), dtype, Device::Cuda);
    if (M == 0) {
        return out;
    }

    dispatch_float(dtype, [&]<typename T>() {
        rmsnorm_kernel<T><<<static_cast<int>(M), kBlockSize, 0, get_cuda_context().stream()>>>(
            x.data<T>(), weight.data<T>(), out.data<T>(), M, K, eps);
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

    const size_t M = rows;
    const size_t K = static_cast<size_t>(K64);
    const DType dtype = x.dtype();

    Tensor residual(x.shape(), dtype, Device::Cuda);
    Tensor normalized(x.shape(), dtype, Device::Cuda);
    if (M == 0) {
        return {std::move(residual), std::move(normalized)};
    }

    dispatch_float(dtype, [&]<typename T>() {
        add_rmsnorm_kernel<T><<<static_cast<int>(M), kBlockSize, 0, get_cuda_context().stream()>>>(
            x.data<T>(), y.data<T>(), weight.data<T>(), residual.data<T>(), normalized.data<T>(), M,
            K, eps);
        check_cuda(cudaGetLastError(), "add_rmsnorm_kernel launch");
    });

    return {std::move(residual), std::move(normalized)};
}

}  // namespace llm
