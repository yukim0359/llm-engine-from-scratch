#pragma once

#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>

namespace llm::cuda {

// Signed INT4 nibble. Shift the 4 bits into the sign position and arithmetic-shift
// them back, so values 8..15 encode -8..-1.
__device__ __forceinline__ int unpack_int4(uint32_t packed, int lane) {
    return static_cast<int32_t>(packed << (28 - 4 * lane)) >> 28;
}

__device__ __forceinline__ __half2 half2_from_bits(uint32_t bits) {
    static_assert(sizeof(__half2_raw) == sizeof(uint32_t));

    __half2_raw raw;
    memcpy(&raw, &bits, sizeof(bits));
    return __half2(raw);
}

// offset_binary contains eight unsigned codes (q + 8).
// Returns signed values q[i] and q[i + 4]. i is in [0, 4).
__device__ __forceinline__ float2 unpack_int4_pair(uint32_t offset_binary, int i) {
    constexpr uint32_t kMask = 0x000f000fu;
    constexpr uint32_t kMagic = 0x64006400u;

    const uint32_t bits = ((offset_binary >> (4 * i)) & kMask) | kMagic;
    const __half2 values = half2_from_bits(bits);
    const __half2 bias = __float2half2_rn(1032.f);
    return __half22float2(__hsub2(values, bias));
}

}  // namespace llm::cuda
