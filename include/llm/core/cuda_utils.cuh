#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>

namespace llm {

inline int elementwise_grid_size(size_t n, int block_size = 256) {
    if (n == 0) {
        return 0;
    }
    return static_cast<int>(std::min<size_t>((n - 1) / static_cast<size_t>(block_size) + 1, 4096));
}

__device__ inline float warp_reduce_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ inline float warp_reduce_max(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

template <int BlockSize>
__device__ float block_reduce_sum(float value) {
    static_assert(BlockSize % 32 == 0, "BlockSize must be a multiple of warp size");
    constexpr int kWarps = BlockSize / 32;
    __shared__ float shared[kWarps];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;

    value = warp_reduce_sum(value);
    if (lane == 0) {
        shared[warp_id] = value;
    }
    __syncthreads();

    value = (warp_id == 0 && lane < kWarps) ? shared[lane] : 0.f;
    if (warp_id == 0) {
        value = warp_reduce_sum(value);
        if (lane == 0) {
            shared[0] = value;
        }
    }
    __syncthreads();
    // Snapshot before return so a later reduce in this block cannot overwrite shared[0]
    // while slower warps are still reading it.
    const float result = shared[0];
    __syncthreads();
    return result;
}

template <int BlockSize>
__device__ float block_reduce_max(float value) {
    static_assert(BlockSize % 32 == 0, "BlockSize must be a multiple of warp size");
    constexpr int kWarps = BlockSize / 32;
    __shared__ float shared[kWarps];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;

    value = warp_reduce_max(value);
    if (lane == 0) {
        shared[warp_id] = value;
    }
    __syncthreads();

    value = (warp_id == 0 && lane < kWarps) ? shared[lane] : -CUDART_INF_F;
    if (warp_id == 0) {
        value = warp_reduce_max(value);
        if (lane == 0) {
            shared[0] = value;
        }
    }
    __syncthreads();
    const float result = shared[0];
    __syncthreads();
    return result;
}

}  // namespace llm
