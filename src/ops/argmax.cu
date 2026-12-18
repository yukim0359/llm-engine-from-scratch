#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

constexpr int kBlockSize = 256;

__device__ void consider_argmax(float& best_v, int& best_i, float value, int index) {
    if (index < 0) {
        return;
    }
    if (best_i < 0 || value > best_v || (value == best_v && index < best_i)) {
        best_v = value;
        best_i = index;
    }
}

__device__ __forceinline__ void warp_reduce_argmax(float& best_v, int& best_i) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        const float v = __shfl_down_sync(0xffffffffu, best_v, offset);
        const int i = __shfl_down_sync(0xffffffffu, best_i, offset);
        consider_argmax(best_v, best_i, v, i);
    }
}

template <typename T>
__global__ void argmax_last_dim_kernel(const T* __restrict__ x, int32_t* __restrict__ out,
                                       int64_t vocab) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const T* row_ptr = x + static_cast<size_t>(row) * static_cast<size_t>(vocab);

    float best_v = -CUDART_INF_F;
    int best_i = -1;
    int invalid = 0;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < vocab; i += blockDim.x) {
        const float value = static_cast<float>(row_ptr[static_cast<size_t>(i)]);
        if (!isfinite(value)) {
            invalid = 1;
            continue;
        }
        consider_argmax(best_v, best_i, value, static_cast<int>(i));
    }

    warp_reduce_argmax(best_v, best_i);

    constexpr int kWarps = kBlockSize / 32;
    __shared__ float warp_v[kWarps];
    __shared__ int warp_i[kWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        warp_v[warp] = best_v;
        warp_i[warp] = best_i;
    }
    const int block_invalid = __syncthreads_or(invalid);

    best_v = -CUDART_INF_F;
    best_i = -1;
    if (warp == 0) {
        if (lane < kWarps) {
            best_v = warp_v[lane];
            best_i = warp_i[lane];
        }
        warp_reduce_argmax(best_v, best_i);
        if (lane == 0) {
            out[row] = block_invalid ? -1 : best_i;
        }
    }
}

}  // namespace

Tensor argmax_last_dim(const Tensor& x) {
    require_cuda_contiguous_floating(x, "x");
    if (x.shape().empty()) {
        throw std::invalid_argument("argmax_last_dim requires a last dimension");
    }

    const int64_t vocab = x.shape().back();
    if (vocab <= 0 || vocab > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("argmax_last_dim vocab size is invalid");
    }

    std::vector<int64_t> out_shape(x.shape().begin(), x.shape().end() - 1);
    if (out_shape.empty()) {
        out_shape.push_back(1);
    }
    const int64_t rows = x.numel() / vocab;
    if (rows > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("argmax_last_dim row count is too large");
    }

    Tensor out(out_shape, DType::INT32, Device::Cuda);
    if (rows == 0) {
        return out;
    }

    cudaStream_t stream = get_cuda_context().stream();
    dispatch_float(x.dtype(), [&]<typename T>() {
        argmax_last_dim_kernel<T><<<static_cast<unsigned>(rows), kBlockSize, 0, stream>>>(
            x.data<T>(), out.data<int32_t>(), vocab);
    });
    check_cuda(cudaGetLastError(), "argmax_last_dim launch");
    return out;
}

}  // namespace llm
