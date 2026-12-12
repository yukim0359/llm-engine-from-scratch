#include <cmath>
#include <limits>
#include <stdexcept>

#include "cuda_check.hpp"
#include "cuda_context.hpp"
#include "cuda_utils.cuh"
#include "dtype_dispatch.hpp"
#include "ops.hpp"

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

}  // namespace

Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps) {
    if (!std::isfinite(eps) || eps <= 0.f) {
        throw std::invalid_argument("eps must be finite and positive");
    }
    if (x.device() != Device::Cuda || weight.device() != Device::Cuda) {
        throw std::invalid_argument("rmsnorm expects CUDA tensors");
    }
    if (!x.is_contiguous() || !weight.is_contiguous()) {
        throw std::invalid_argument("requires contiguous tensor");
    }
    if (x.dtype() != weight.dtype()) {
        throw std::invalid_argument("rmsnorm dtype mismatch");
    }
    if (x.dtype() != DType::FP32 && x.dtype() != DType::FP16 && x.dtype() != DType::BF16) {
        throw std::invalid_argument("unsupported rmsnorm dtype");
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

    const size_t rows = x.numel() / static_cast<size_t>(K64);
    if (rows > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("M does not fit in int");
    }

    const size_t M = rows;
    const size_t K = static_cast<size_t>(K64);
    const DType dtype = x.dtype();

    Tensor y(x.shape(), dtype, Device::Cuda);
    if (M == 0) {
        return y;
    }

    dispatch_float(dtype, [&]<typename T>() {
        rmsnorm_kernel<T><<<static_cast<int>(M), kBlockSize, 0, get_cuda_context().stream()>>>(
            x.data<T>(), weight.data<T>(), y.data<T>(), M, K, eps);
        check_cuda(cudaGetLastError(), "rmsnorm_kernel launch");
    });

    return y;
}
