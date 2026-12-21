#pragma once

#include <cstring>

#include "llm/core/quantized_weight.hpp"
#include "llm/cuda/cuda_utils.cuh"
#include "llm/cuda/int4_utils.cuh"

namespace llm::cuda {

constexpr int kInt4WarpSize = 32;
constexpr int kInt4WordsPerGroup = static_cast<int>(kInt4SupportedGroupSize / kInt4ValuesPerWord);

// Eight FP16/BF16 activations, one 16-byte load.
template <typename T>
struct alignas(16) Activation8 {
    static_assert(sizeof(T) == 2);
    T v[kInt4ValuesPerWord];
};

template <typename T>
__device__ __forceinline__ Activation8<T> load_activation8(const T* row, int64_t pack) {
    const uint4 raw = reinterpret_cast<const uint4*>(row)[pack];
    Activation8<T> out;
    memcpy(&out, &raw, sizeof(raw));
    return out;
}

// Dot product of one activation row with one INT4 weight row.
// Every lane in the warp must call it. The full sum is valid on lane 0.
template <typename T, typename TScale>
__device__ __forceinline__ float int4_row_dot(const T* x_row, const int32_t* weight_row,
                                              const TScale* scale_row, int64_t packs) {
    static_assert(sizeof(T) == 2);
    const int lane = threadIdx.x % kInt4WarpSize;
    float acc = 0.f;
    for (int64_t p = lane; p < packs; p += kInt4WarpSize) {
        const uint32_t word = static_cast<uint32_t>(weight_row[p]);
        const uint32_t offset_binary = word ^ 0x88888888u;
        const float scale = static_cast<float>(scale_row[p / kInt4WordsPerGroup]);
        const Activation8<T> xv = load_activation8(x_row, p);
        float partial = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 q = unpack_int4_pair(offset_binary, i);
            partial += q.x * static_cast<float>(xv.v[i]);
            partial += q.y * static_cast<float>(xv.v[i + 4]);
        }
        acc += scale * partial;
    }
    return warp_reduce_sum(acc);
}

}  // namespace llm::cuda
