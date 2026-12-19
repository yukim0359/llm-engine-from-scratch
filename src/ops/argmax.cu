#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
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
// TODO: retune the chunk and the CTA target on GH200.
constexpr int kMinChunkSize = 1024;
constexpr int kTargetCtas = 256;
constexpr int kMaxGridY = 65535;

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

// Winner is valid on thread 0 only. invalid is the block-wide OR.
__device__ void block_reduce_argmax(float& best_v, int& best_i, int& invalid) {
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
    }
    invalid = block_invalid;
}

int split_parts(int64_t rows, int64_t vocab) {
    if (rows >= kTargetCtas || vocab <= kMinChunkSize) {
        return 1;
    }
    const int64_t max_parts = (vocab + kMinChunkSize - 1) / kMinChunkSize;
    const int64_t wanted = (kTargetCtas + rows - 1) / rows;
    int64_t parts = std::min(max_parts, wanted);
    parts = std::min<int64_t>(parts, kMaxGridY);
    if (parts < 2) {
        return 1;
    }
    return static_cast<int>(parts);
}

std::vector<int64_t> argmax_output_shape(const Tensor& x) {
    if (x.shape().empty()) {
        throw std::invalid_argument("argmax_last_dim requires a last dimension");
    }

    std::vector<int64_t> shape(x.shape().begin(), x.shape().end() - 1);
    if (shape.empty()) {
        shape.push_back(1);
    }
    return shape;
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

    block_reduce_argmax(best_v, best_i, invalid);
    if (threadIdx.x == 0) {
        out[row] = invalid ? -1 : best_i;
    }
}

template <typename T>
__global__ void argmax_partial_kernel(const T* __restrict__ x, float* __restrict__ partial_values,
                                      int32_t* __restrict__ partial_indices, int64_t vocab,
                                      int64_t chunk) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int part = static_cast<int>(blockIdx.y);
    const int64_t begin = static_cast<int64_t>(part) * chunk;
    const int64_t end = begin + chunk < vocab ? begin + chunk : vocab;
    const T* row_ptr = x + static_cast<size_t>(row) * static_cast<size_t>(vocab);

    float best_v = -CUDART_INF_F;
    int best_i = -1;
    int invalid = 0;
    for (int64_t i = begin + static_cast<int64_t>(threadIdx.x); i < end; i += blockDim.x) {
        const float value = static_cast<float>(row_ptr[static_cast<size_t>(i)]);
        if (!isfinite(value)) {
            invalid = 1;
            continue;
        }
        consider_argmax(best_v, best_i, value, static_cast<int>(i));
    }

    block_reduce_argmax(best_v, best_i, invalid);
    if (threadIdx.x == 0) {
        const size_t slot = static_cast<size_t>(row) * gridDim.y + static_cast<size_t>(part);
        partial_values[slot] = best_v;
        partial_indices[slot] = invalid ? -1 : best_i;
    }
}

__global__ void argmax_merge_kernel(const float* __restrict__ partial_values,
                                    const int32_t* __restrict__ partial_indices,
                                    int32_t* __restrict__ out, int parts) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(parts);
    const float* values = partial_values + base;
    const int32_t* indices = partial_indices + base;

    float best_v = -CUDART_INF_F;
    int best_i = -1;
    int invalid = 0;
    for (int part = static_cast<int>(threadIdx.x); part < parts; part += blockDim.x) {
        const int index = indices[part];
        if (index < 0) {
            invalid = 1;
            continue;
        }
        consider_argmax(best_v, best_i, values[part], index);
    }

    block_reduce_argmax(best_v, best_i, invalid);
    if (threadIdx.x == 0) {
        out[row] = invalid ? -1 : best_i;
    }
}

}  // namespace

void argmax_last_dim_out(const Tensor& x, Tensor& out) {
    require_cuda_contiguous_floating(x, "x");
    require_cuda_contiguous(out, "out");
    if (out.dtype() != DType::INT32) {
        throw std::invalid_argument("argmax_last_dim output must be INT32");
    }

    const std::vector<int64_t> out_shape = argmax_output_shape(x);
    const int64_t vocab = x.shape().back();
    if (vocab <= 0 || vocab > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("argmax_last_dim vocab size is invalid");
    }
    if (out.shape() != out_shape) {
        throw std::invalid_argument("argmax_last_dim output shape mismatch");
    }
    const int64_t rows = x.numel() / vocab;
    if (rows > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("argmax_last_dim row count is too large");
    }
    if (rows == 0) {
        return;
    }

    cudaStream_t stream = get_cuda_context().stream();
    const int parts = split_parts(rows, vocab);
    if (parts == 1) {
        dispatch_float(x.dtype(), [&]<typename T>() {
            argmax_last_dim_kernel<T><<<static_cast<unsigned>(rows), kBlockSize, 0, stream>>>(
                x.data<T>(), out.data<int32_t>(), vocab);
        });
        check_cuda(cudaGetLastError(), "argmax_last_dim launch");
        return;
    }

    const int64_t chunk = (vocab + parts - 1) / parts;
    Tensor partial_values({rows, parts}, DType::FP32, Device::Cuda);
    Tensor partial_indices({rows, parts}, DType::INT32, Device::Cuda);
    const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(parts));
    dispatch_float(x.dtype(), [&]<typename T>() {
        argmax_partial_kernel<T>
            <<<grid, kBlockSize, 0, stream>>>(x.data<T>(), partial_values.data<float>(),
                                              partial_indices.data<int32_t>(), vocab, chunk);
    });
    check_cuda(cudaGetLastError(), "argmax_partial launch");
    argmax_merge_kernel<<<static_cast<unsigned>(rows), kBlockSize, 0, stream>>>(
        partial_values.data<float>(), partial_indices.data<int32_t>(), out.data<int32_t>(), parts);
    check_cuda(cudaGetLastError(), "argmax_merge launch");
}

Tensor argmax_last_dim(const Tensor& x) {
    Tensor out(argmax_output_shape(x), DType::INT32, Device::Cuda);
    argmax_last_dim_out(x, out);
    return out;
}

}  // namespace llm
