#include <limits>
#include <stdexcept>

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

// TODO: cache x / exp(x-m) in registers to cut the 3 passes / 2x expf.
template <typename T>
__global__ void softmax_kernel(const T* __restrict__ x, T* __restrict__ y, size_t M, size_t K) {
    const size_t row = blockIdx.x;
    if (row >= M) {
        return;
    }

    const T* x_row = x + row * K;
    T* y_row = y + row * K;

    float max_val = -CUDART_INF_F;
    for (size_t i = threadIdx.x; i < K; i += blockDim.x) {
        max_val = fmaxf(max_val, static_cast<float>(x_row[i]));
    }
    max_val = block_reduce_max<kBlockSize>(max_val);

    float sum = 0.f;
    for (size_t i = threadIdx.x; i < K; i += blockDim.x) {
        sum += expf(static_cast<float>(x_row[i]) - max_val);
    }
    sum = block_reduce_sum<kBlockSize>(sum);
    const float inv_sum = 1.f / sum;

    for (size_t i = threadIdx.x; i < K; i += blockDim.x) {
        const float v = expf(static_cast<float>(x_row[i]) - max_val);
        y_row[i] = static_cast<T>(v * inv_sum);
    }
}

}  // namespace

Tensor softmax(const Tensor& x) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(x, "x");

    if (x.shape().empty()) {
        throw std::invalid_argument("softmax expects x[...,K]");
    }

    const int64_t K64 = x.shape().back();
    if (K64 == 0) {
        throw std::invalid_argument("softmax requires K > 0");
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
        softmax_kernel<T><<<static_cast<int>(M), kBlockSize, 0, get_cuda_context().stream()>>>(
            x.data<T>(), y.data<T>(), M, K);
        check_cuda(cudaGetLastError(), "softmax_kernel launch");
    });

    return y;
}

}  // namespace llm
