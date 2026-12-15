#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace llm {

// --- Host launch helpers -----------------------------------------------------

inline int elementwise_grid_size(size_t n, int block_size = 256) {
    if (n == 0) {
        return 0;
    }
    return static_cast<int>(std::min<size_t>((n - 1) / static_cast<size_t>(block_size) + 1, 4096));
}

// --- Warp / block reductions -------------------------------------------------
//
// Naming:
// - warp_reduce_*     : __shfl_down tree. Correct result only on lane 0.
// - warp_allreduce_*  : __shfl_xor butterfly. All lanes in each Width-group get the result.
// - block_reduce_*    : CTA reduce via shared memory. All threads get the result.
//
// Mask is always 0xffffffffu: the full warp must participate even when Width < 32.
// Width only sets the shuffle width / subgroup size, not which lanes may call.

// Result valid on lane 0 only (other lanes hold partials).
__device__ inline float warp_reduce_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

// Result valid on lane 0 only (other lanes hold partials).
__device__ inline float warp_reduce_max(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

// Butterfly all-reduce within each contiguous Width-lane group.
// Every lane in the group receives the reduced value (e.g. Width=4 for MMA groups).
template <int Width = 32>
__device__ __forceinline__ float warp_allreduce_sum(float value) {
    static_assert(Width > 0 && Width <= 32, "Width must be in (0, 32]");
    static_assert((Width & (Width - 1)) == 0, "Width must be a power of two");
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset, Width);
    }
    return value;
}

template <int Width = 32>
__device__ __forceinline__ float warp_allreduce_max(float value) {
    static_assert(Width > 0 && Width <= 32, "Width must be in (0, 32]");
    static_assert((Width & (Width - 1)) == 0, "Width must be a power of two");
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset, Width));
    }
    return value;
}

// Result broadcast to all threads in the block.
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

// Result broadcast to all threads in the block.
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

// --- Shared memory / async copy / packing ------------------------------------

// XOR swizzle over an 8-row × 64-element period (col ^= (row&7)*8).
// Stride must be a multiple of 64 so swizzled columns stay in-range.
template <int Stride>
__device__ __forceinline__ int swizzle_8x64_index(int row, int col) {
    static_assert(Stride > 0 && Stride % 64 == 0,
                  "swizzle_8x64_index requires Stride to be a positive multiple of 64");
    return row * Stride + (col ^ ((row & 7) * 8));
}

// Vector transfer width in bytes (cp.async / uint4 store).
inline constexpr int kVectorBytes = 16;

// ptr must be 16-byte aligned.
__device__ __forceinline__ void store_16b(void* ptr, uint4 value) {
    *reinterpret_cast<uint4*>(ptr) = value;
}

// Global → shared without a register bounce (Ampere+). 16 B aligned src/dst required.
__device__ __forceinline__ void cp_async_16B(void* smem_dst, const void* gmem_src) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :
                 : "r"(smem_addr), "l"(gmem_src)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Wait until at most N committed cp.async groups remain outstanding.
// N=0 waits for all prior groups (not the same as PTX cp.async.wait_all, which
// also commits).
template <int N = 0>
__device__ __forceinline__ void cp_async_wait_group() {
    static_assert(N >= 0, "cp.async.wait_group N must be non-negative");
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// Converts two FP32 values to packed FP16/BF16.
// Bits  0..15: converted lo
// Bits 16..31: converted hi
// (PTX cvt.*.f16x2/bf16x2 takes sources as hi, lo — argument order is swapped below.)
template <typename T>
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    uint32_t packed;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(lo), "f"(hi));
    } else {
        static_assert(std::is_same_v<T, __half>);
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(lo), "f"(hi));
    }
    return packed;
}

}  // namespace llm
