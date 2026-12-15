#pragma once

// Thin PTX wrappers for mma.sync.aligned.m16n8k16.row.col with FP16/BF16 inputs
// and FP32 accumulators. Targets SM80+ (Ampere and later).
//
// Not a general MMA framework: each MMA shape gets its own namespace (see m16n8k16).
// CuTe-style: explicit fragment types + inline PTX, without a full layout system.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace llm::cuda::m16n8k16 {

// Per-lane A fragment (.f16/.bf16 → .f16x2 in each uint32).
//
// g = lane_id / 4
// t = lane_id % 4
//
// Across the four .f16x2 registers, this lane holds eight A elements on rows
// g and g+8, covering two k-groups of width 8 (see PTX ISA mma.m16n8k16).
// Values are packed as .f16x2: low/high 16 bits = adjacent k (or column) pairs.
struct FragmentA {
    uint32_t x0, x1, x2, x3;
};

// Per-lane B fragment for one m16n8k16 B tile (.f16x2 × 2).
struct FragmentB {
    uint32_t x0, x1;
};

// Per-lane accumulator layout for mma.m16n8k16.
//
// g = lane_id / 4
// c = (lane_id % 4) * 2
//
// x0 = C[g    ][c    ]
// x1 = C[g    ][c + 1]
// x2 = C[g + 8][c    ]
// x3 = C[g + 8][c + 1]
//
// Four consecutive lanes collectively own one row (columns 0..7 via c = 0,2,4,6).
struct Accumulator {
    float x0, x1, x2, x3;
};

// Two adjacent 8-wide B tiles from one ldmatrix.x4.
struct FragmentBPair {
    FragmentB first;
    FragmentB second;
};

template <typename T>
__device__ __forceinline__ void mma(Accumulator& c, const FragmentA& a, const FragmentB& b) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%0, %1, %2, %3};"
            : "+f"(c.x0), "+f"(c.x1), "+f"(c.x2), "+f"(c.x3)
            : "r"(a.x0), "r"(a.x1), "r"(a.x2), "r"(a.x3), "r"(b.x0), "r"(b.x1));
    } else {
        static_assert(std::is_same_v<T, __half>);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%0, %1, %2, %3};"
            : "+f"(c.x0), "+f"(c.x1), "+f"(c.x2), "+f"(c.x3)
            : "r"(a.x0), "r"(a.x1), "r"(a.x2), "r"(a.x3), "r"(b.x0), "r"(b.x1));
    }
}

// ldmatrix.m8n8.x4.b16 → FragmentA for one 16×16 smem tile used as MMA A.
//
// Preconditions:
// - All 32 lanes of the warp must participate.
// - ptr must point to shared memory.
// - Each lane supplies a valid 16-byte-aligned row address.
// - Shared memory writes must be visible before this call (ldmatrix does not wait).
// - Row addresses must follow the required fragment layout.
//
// Address pattern for a 16-row × 16-col block starting at (row0, col0):
//
//   addr = &smem[row0 + (lane % 16)][col0 + (lane / 16) * 8]
//
// Lanes 0..15  → rows row0..row0+15 at column col0
// Lanes 16..31 → rows row0..row0+15 at column col0+8
//
// That is four 8×8 matrices (x4), which ldmatrix packs into the per-lane FragmentA
// layout expected by mma.m16n8k16.
__device__ __forceinline__ FragmentA load_matrix_a(const void* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    FragmentA a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a.x0), "=r"(a.x1), "=r"(a.x2), "=r"(a.x3)
                 : "r"(addr)
                 : "memory");
    return a;
}

// Loads two adjacent 16x8 MMA B fragments.
//
// Preconditions: same as load_matrix_a (full warp, shared ptr, 16B-aligned rows,
// prior smem writes visible, addresses match the fragment layout below).
//
// Transpose=false:
//   Source: row-major representation of B^T (16x16).
//   first/second correspond to adjacent rows of B^T
//   (i.e. adjacent 8-column tiles of logical B after the MMA B layout mapping).
//
// Transpose=true:
//   Source: row-major representation of B (16x16).
//   .trans remaps each 8-element smem vector into the B register layout;
//   it does not mean the MMA computes with B^T as the mathematical operand.
//   first/second correspond to adjacent columns (8-wide tiles) of logical B.
//
// In both cases, the resulting fragments represent two adjacent 8-column tiles
// of logical B for mma.m16n8k16.
template <bool Transpose>
__device__ __forceinline__ FragmentBPair load_matrix_b_pair(const void* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    FragmentBPair b;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(b.first.x0), "=r"(b.first.x1), "=r"(b.second.x0), "=r"(b.second.x1)
                     : "r"(addr)
                     : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(b.first.x0), "=r"(b.first.x1), "=r"(b.second.x0), "=r"(b.second.x1)
                     : "r"(addr)
                     : "memory");
    }
    return b;
}

// Scale both C rows owned by this lane (see Accumulator):
// x0/x1 ← row g, x2/x3 ← row g+8.
__device__ __forceinline__ void scale_accumulator_rows(Accumulator& c, float alpha0, float alpha1) {
    c.x0 *= alpha0;
    c.x1 *= alpha0;
    c.x2 *= alpha1;
    c.x3 *= alpha1;
}

}  // namespace llm::cuda::m16n8k16
