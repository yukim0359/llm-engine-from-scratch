#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/cuda/cuda_utils.cuh"
#include "llm/cuda/mma.cuh"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

namespace mma16 = llm::cuda::m16n8k16;
using MmaA = mma16::FragmentA;
using MmaB = mma16::FragmentB;
using MmaAcc = mma16::Accumulator;
using MmaBPair = mma16::FragmentBPair;
using mma16::load_matrix_a;
using mma16::load_matrix_b_pair;
using mma16::mma;
using mma16::scale_accumulator_rows;

// Tile / launch traits shared by kernel and host launcher (CUTLASS-style).
template <typename T, int HeadDim, int BlockQ = 128, int BlockKV = 64>
struct FlashAttentionConfig {
    using Element = T;

    static constexpr int D = HeadDim;
    static constexpr int BQ = BlockQ;
    static constexpr int BK = BlockKV;

    static constexpr int kWarpSize = 32;
    static constexpr int kQueriesPerWarp = 32;
    static constexpr int kNumWarps = BQ / kQueriesPerWarp;
    static constexpr int kThreads = kNumWarps * kWarpSize;

    static constexpr int kScoreFragments = BK / 8;
    static constexpr int kOutputFragments = D / 8;
    static constexpr int kVecWidth = kVectorBytes / static_cast<int>(sizeof(Element));
    static constexpr int kDVec = D / kVecWidth;

    static constexpr int kSharedMemoryBytes = static_cast<int>(sizeof(T) * (BQ + 2 * BK) * D);

    static_assert(D == 64 || D == 128, "flash attention supports D=64/128");
    static_assert(BQ == 64 || BQ == 128, "flash attention supports BQ=64/128");
    static_assert(BQ % kQueriesPerWarp == 0, "each warp owns 32 queries");
    static_assert(BK > 0 && BK % 16 == 0, "BK must be a positive multiple of 16");
    static_assert(kScoreFragments % 2 == 0, "ldmatrix.x4 K pairs require even score fragments");
    static_assert(kOutputFragments % 2 == 0, "ldmatrix.x4 V pairs require even output fragments");
    static_assert(sizeof(T) == 2, "flash attention currently expects 2-byte elements");
    static_assert(D % kVecWidth == 0, "D must be a multiple of the vector width");
    static_assert(sizeof(Element) * kVecWidth == kVectorBytes, "kVecWidth must span kVectorBytes");
};

// Issues cp.async (or zero-fill) into q_smem. Does not commit/wait or synchronize;
// the caller must cp_async_commit_group / wait_group (and syncthreads if other warps will read).
template <typename Config>
__device__ __forceinline__ void load_query_tile(typename Config::Element* q_smem,
                                                const typename Config::Element* q, int tid,
                                                int64_t q0, int64_t Sq, int64_t Hq, int64_t b,
                                                int64_t hq) {
    constexpr int D = Config::D;
    constexpr int BQ = Config::BQ;
    constexpr int Threads = Config::kThreads;
    constexpr int kDVec = Config::kDVec;

    for (int i = tid; i < BQ * kDVec; i += Threads) {
        const int r = i / kDVec;
        const int d = (i % kDVec) * Config::kVecWidth;
        const int si = swizzle_8x64_index<D>(r, d);
        if (q0 + r < Sq) {
            const int64_t idx = ((b * Sq + q0 + r) * Hq + hq) * D + d;
            cp_async_16B(q_smem + si, q + idx);
        } else {
            store_16b(q_smem + si, uint4{0, 0, 0, 0});
        }
    }
}

// Issues cp.async (or zero-fill) into k_smem / v_smem. Does not commit/wait or
// synchronize; the caller must cp_async_commit_group / wait_group and __syncthreads before use.
template <typename Config>
__device__ __forceinline__ void load_kv_tile(typename Config::Element* k_smem,
                                             typename Config::Element* v_smem,
                                             const typename Config::Element* k,
                                             const typename Config::Element* v, int tid, int64_t k0,
                                             int64_t Sk, int64_t Hkv, int64_t b, int64_t hkv) {
    constexpr int D = Config::D;
    constexpr int BK = Config::BK;
    constexpr int Threads = Config::kThreads;
    constexpr int kDVec = Config::kDVec;

    for (int i = tid; i < BK * kDVec; i += Threads) {
        const int r = i / kDVec;
        const int d = (i % kDVec) * Config::kVecWidth;
        const int64_t ki = k0 + r;
        const int si = swizzle_8x64_index<D>(r, d);
        if (ki < Sk) {
            const int64_t idx = ((b * Sk + ki) * Hkv + hkv) * D + d;
            cp_async_16B(k_smem + si, k + idx);
            cp_async_16B(v_smem + si, v + idx);
        } else {
            store_16b(k_smem + si, uint4{0, 0, 0, 0});
            store_16b(v_smem + si, uint4{0, 0, 0, 0});
        }
    }
}

// Accumulates Q @ K^T into scores0 and scores1.
// The caller must zero-initialize both score fragments.
// Q and K must be visible to all participating threads.
template <typename Config>
__device__ __forceinline__ void compute_qk(MmaAcc (&scores0)[Config::kScoreFragments],
                                           MmaAcc (&scores1)[Config::kScoreFragments],
                                           const typename Config::Element* q_smem,
                                           const typename Config::Element* k_smem, int warp,
                                           int lane) {
    using T = typename Config::Element;
    constexpr int D = Config::D;
    constexpr int kQPerWarp = Config::kQueriesPerWarp;
    constexpr int kScoreFragments = Config::kScoreFragments;

#pragma unroll 1
    for (int d0 = 0; d0 < D; d0 += 16) {
        const int qc = d0 + (lane / 16) * 8;
        const MmaA a0 =
            load_matrix_a(q_smem + swizzle_8x64_index<D>(warp * kQPerWarp + (lane % 16), qc));
        const MmaA a1 =
            load_matrix_a(q_smem + swizzle_8x64_index<D>(warp * kQPerWarp + 16 + (lane % 16), qc));

        auto load_k_pair = [&](int j) {
            const int kr = (j + lane / 16) * 8 + (lane % 8);
            const int kc = d0 + ((lane / 8) % 2) * 8;
            return load_matrix_b_pair<false>(k_smem + swizzle_8x64_index<D>(kr, kc));
        };

        MmaBPair cur = load_k_pair(0);
#pragma unroll
        for (int j = 0; j < kScoreFragments - 2; j += 2) {
            const MmaBPair next = load_k_pair(j + 2);
            mma<T>(scores0[j], a0, cur.first);
            mma<T>(scores0[j + 1], a0, cur.second);
            mma<T>(scores1[j], a1, cur.first);
            mma<T>(scores1[j + 1], a1, cur.second);
            cur = next;
        }
        mma<T>(scores0[kScoreFragments - 2], a0, cur.first);
        mma<T>(scores0[kScoreFragments - 1], a0, cur.second);
        mma<T>(scores1[kScoreFragments - 2], a1, cur.first);
        mma<T>(scores1[kScoreFragments - 1], a1, cur.second);
    }
}

struct SoftmaxRowState {
    // Unscaled row maximum, replicated across 4 lanes.
    float max = -INFINITY;

    // Lane-local exponential sum.
    // Reduced across 4 lanes only in the epilogue.
    float sum = 0.f;
};

// One 16-query MMA tile: two query rows owned by this thread (lane_group / lane_group+8).
struct SoftmaxFragmentState {
    SoftmaxRowState row0;
    SoftmaxRowState row1;
};

struct RescaleFactors {
    float row0;
    float row1;
};

template <typename Config>
__device__ __forceinline__ RescaleFactors update_online_softmax(
    MmaAcc (&scores)[Config::kScoreFragments], SoftmaxFragmentState& state, int64_t k0,
    int fragment_col, int64_t qi0, int64_t qi1, int64_t Sq, int64_t Sk, int64_t offset, bool causal,
    bool is_unmasked_tile, float scale_log2) {
    constexpr int kScoreFragments = Config::kScoreFragments;

    float tile_m0 = -INFINITY;
    float tile_m1 = -INFINITY;

#pragma unroll
    for (int j = 0; j < kScoreFragments; ++j) {
        const int64_t ki0 = k0 + j * 8 + fragment_col;
        const int64_t ki1 = ki0 + 1;
        MmaAcc& x = scores[j];

        if (!is_unmasked_tile) {
            if (qi0 >= Sq || ki0 >= Sk || (causal && ki0 > offset + qi0)) {
                x.x0 = -INFINITY;
            }
            if (qi0 >= Sq || ki1 >= Sk || (causal && ki1 > offset + qi0)) {
                x.x1 = -INFINITY;
            }
            if (qi1 >= Sq || ki0 >= Sk || (causal && ki0 > offset + qi1)) {
                x.x2 = -INFINITY;
            }
            if (qi1 >= Sq || ki1 >= Sk || (causal && ki1 > offset + qi1)) {
                x.x3 = -INFINITY;
            }
        }

        tile_m0 = fmaxf(tile_m0, fmaxf(x.x0, x.x1));
        tile_m1 = fmaxf(tile_m1, fmaxf(x.x2, x.x3));
    }

    tile_m0 = warp_allreduce_max<4>(tile_m0);
    tile_m1 = warp_allreduce_max<4>(tile_m1);

    const float new_m0 = fmaxf(state.row0.max, tile_m0);
    const float new_m1 = fmaxf(state.row1.max, tile_m1);
    RescaleFactors alpha;
    alpha.row0 =
        (state.row0.max != -INFINITY) ? exp2f((state.row0.max - new_m0) * scale_log2) : 0.f;
    alpha.row1 =
        (state.row1.max != -INFINITY) ? exp2f((state.row1.max - new_m1) * scale_log2) : 0.f;

    const float max_scaled0 = (new_m0 == -INFINITY) ? 0.f : (new_m0 * scale_log2);
    const float max_scaled1 = (new_m1 == -INFINITY) ? 0.f : (new_m1 * scale_log2);

    float tile_l0 = 0.f;
    float tile_l1 = 0.f;
#pragma unroll
    for (int j = 0; j < kScoreFragments; ++j) {
        MmaAcc& x = scores[j];
        x.x0 = exp2f(fmaf(x.x0, scale_log2, -max_scaled0));
        x.x1 = exp2f(fmaf(x.x1, scale_log2, -max_scaled0));
        x.x2 = exp2f(fmaf(x.x2, scale_log2, -max_scaled1));
        x.x3 = exp2f(fmaf(x.x3, scale_log2, -max_scaled1));
        tile_l0 += x.x0 + x.x1;
        tile_l1 += x.x2 + x.x3;
    }

    state.row0.sum = alpha.row0 * state.row0.sum + tile_l0;
    state.row1.sum = alpha.row1 * state.row1.sum + tile_l1;
    state.row0.max = new_m0;
    state.row1.max = new_m1;
    return alpha;
}

// Pack online-softmax P into an MMA A fragment for PV (P @ V).
//
// Each scores[t] is an m16n8 C tile over K-columns [8*t, 8*t+8). MMA A for m16n8k16
// needs eight .f16 values on rows g/g+8 spanning k-width 16, so two adjacent score
// tiles (8+8) become one A fragment. Column ranges are lane-local:
//
//   c = (lane % 4) * 2
//
//   prob.x0: row g,     k[c     : c + 2]   ← pack(scores[2j].x0,   scores[2j].x1)
//   prob.x1: row g + 8, k[c     : c + 2]   ← pack(scores[2j].x2,   scores[2j].x3)
//   prob.x2: row g,     k[c + 8 : c + 10]  ← pack(scores[2j+1].x0, scores[2j+1].x1)
//   prob.x3: row g + 8, k[c + 8 : c + 10]  ← pack(scores[2j+1].x2, scores[2j+1].x3)
//
// The other three lanes in the group cover the remaining columns via their own c.
template <typename Config>
__device__ __forceinline__ void pack_probabilities(const MmaAcc (&scores)[Config::kScoreFragments],
                                                   MmaA (&prob)[Config::BK / 16]) {
    using T = typename Config::Element;
    constexpr int BK = Config::BK;
#pragma unroll
    for (int j = 0; j < BK / 16; ++j) {
        prob[j] = MmaA{pack2<T>(scores[2 * j].x0, scores[2 * j].x1),
                       pack2<T>(scores[2 * j].x2, scores[2 * j].x3),
                       pack2<T>(scores[2 * j + 1].x0, scores[2 * j + 1].x1),
                       pack2<T>(scores[2 * j + 1].x2, scores[2 * j + 1].x3)};
    }
}

template <typename Config>
__device__ __forceinline__ void accumulate_pv(MmaAcc (&out_acc0)[Config::kOutputFragments],
                                              MmaAcc (&out_acc1)[Config::kOutputFragments],
                                              const MmaA (&prob0)[Config::BK / 16],
                                              const MmaA (&prob1)[Config::BK / 16],
                                              const typename Config::Element* v_smem, int lane,
                                              RescaleFactors alpha0, RescaleFactors alpha1) {
    using T = typename Config::Element;
    constexpr int D = Config::D;
    constexpr int BK = Config::BK;
    constexpr int kOutputFragments = Config::kOutputFragments;

#pragma unroll
    for (int j = 0; j < kOutputFragments; j += 2) {
        scale_accumulator_rows(out_acc0[j], alpha0.row0, alpha0.row1);
        scale_accumulator_rows(out_acc0[j + 1], alpha0.row0, alpha0.row1);
        scale_accumulator_rows(out_acc1[j], alpha1.row0, alpha1.row1);
        scale_accumulator_rows(out_acc1[j + 1], alpha1.row0, alpha1.row1);

        auto load_v_pair = [&](int t) {
            const int vr = t * 16 + (lane % 16);
            const int vc = (j + lane / 16) * 8;
            return load_matrix_b_pair<true>(v_smem + swizzle_8x64_index<D>(vr, vc));
        };

        MmaBPair cur = load_v_pair(0);
#pragma unroll
        for (int t = 0; t < BK / 16 - 1; ++t) {
            const MmaBPair next = load_v_pair(t + 1);
            mma<T>(out_acc0[j], prob0[t], cur.first);
            mma<T>(out_acc0[j + 1], prob0[t], cur.second);
            mma<T>(out_acc1[j], prob1[t], cur.first);
            mma<T>(out_acc1[j + 1], prob1[t], cur.second);
            cur = next;
        }
        mma<T>(out_acc0[j], prob0[BK / 16 - 1], cur.first);
        mma<T>(out_acc0[j + 1], prob0[BK / 16 - 1], cur.second);
        mma<T>(out_acc1[j], prob1[BK / 16 - 1], cur.first);
        mma<T>(out_acc1[j + 1], prob1[BK / 16 - 1], cur.second);
    }
}

template <typename Config>
__device__ __forceinline__ void normalize_and_store(
    typename Config::Element* out, const MmaAcc (&out_acc0)[Config::kOutputFragments],
    const MmaAcc (&out_acc1)[Config::kOutputFragments], SoftmaxFragmentState state0,
    SoftmaxFragmentState state1, int fragment_col, int64_t qi00, int64_t qi01, int64_t qi10,
    int64_t qi11, int64_t Sq, int64_t Hq, int64_t b, int64_t hq) {
    using T = typename Config::Element;
    constexpr int D = Config::D;
    constexpr int kOutputFragments = Config::kOutputFragments;

    const float l00 = warp_allreduce_sum<4>(state0.row0.sum);
    const float l01 = warp_allreduce_sum<4>(state0.row1.sum);
    const float l10 = warp_allreduce_sum<4>(state1.row0.sum);
    const float l11 = warp_allreduce_sum<4>(state1.row1.sum);

    const float inv00 = (l00 > 0.f) ? (1.f / l00) : 0.f;
    const float inv01 = (l01 > 0.f) ? (1.f / l01) : 0.f;
    const float inv10 = (l10 > 0.f) ? (1.f / l10) : 0.f;
    const float inv11 = (l11 > 0.f) ? (1.f / l11) : 0.f;

#pragma unroll
    for (int j = 0; j < kOutputFragments; ++j) {
        const int d = j * 8 + fragment_col;
        const MmaAcc& c0 = out_acc0[j];
        const MmaAcc& c1 = out_acc1[j];

        if (qi00 < Sq) {
            const int64_t idx = ((b * Sq + qi00) * Hq + hq) * D + d;
            out[idx] = static_cast<T>(c0.x0 * inv00);
            out[idx + 1] = static_cast<T>(c0.x1 * inv00);
        }
        if (qi01 < Sq) {
            const int64_t idx = ((b * Sq + qi01) * Hq + hq) * D + d;
            out[idx] = static_cast<T>(c0.x2 * inv01);
            out[idx + 1] = static_cast<T>(c0.x3 * inv01);
        }
        if (qi10 < Sq) {
            const int64_t idx = ((b * Sq + qi10) * Hq + hq) * D + d;
            out[idx] = static_cast<T>(c1.x0 * inv10);
            out[idx + 1] = static_cast<T>(c1.x1 * inv10);
        }
        if (qi11 < Sq) {
            const int64_t idx = ((b * Sq + qi11) * Hq + hq) * D + d;
            out[idx] = static_cast<T>(c1.x2 * inv11);
            out[idx + 1] = static_cast<T>(c1.x3 * inv11);
        }
    }
}

// Sliced-Q FlashAttention (FA2-like): each warp owns 32 queries (two 16-row MMA tiles).
template <typename T, int D, int BQ = 128, int BK = 64>
__global__ void __launch_bounds__(FlashAttentionConfig<T, D, BQ, BK>::kThreads, 2)
    flash_attention_mma_kernel(const T* __restrict__ q, const T* __restrict__ k,
                               const T* __restrict__ v, T* __restrict__ out, int64_t Sq, int64_t Sk,
                               int64_t Hq, int64_t Hkv, bool causal, float scale) {
    using Config = FlashAttentionConfig<T, D, BQ, BK>;
    constexpr int kQPerWarp = Config::kQueriesPerWarp;
    constexpr int kScoreFragments = Config::kScoreFragments;
    constexpr int kOutputFragments = Config::kOutputFragments;

    // D=128: Q 32 KiB + K/V 32 KiB = 64 KiB → dynamic smem (+ MaxDynamicSharedMemorySize).
    extern __shared__ __align__(32) char smem_raw[];
    T* q_smem = reinterpret_cast<T*>(smem_raw);
    T* k_smem = q_smem + BQ * D;
    T* v_smem = k_smem + BK * D;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / Config::kWarpSize;
    const int lane = tid % Config::kWarpSize;

    const int lane_group = lane / 4;
    const int fragment_col = (lane % 4) * 2;

    const int64_t q0 = static_cast<int64_t>(blockIdx.x) * BQ;
    const int64_t hq = blockIdx.y;
    const int64_t b = blockIdx.z;
    const int64_t hkv = hq / (Hq / Hkv);

    const int64_t qi00 = q0 + warp * kQPerWarp + lane_group;
    const int64_t qi01 = qi00 + 8;
    const int64_t qi10 = q0 + warp * kQPerWarp + 16 + lane_group;
    const int64_t qi11 = qi10 + 8;

    SoftmaxFragmentState state0;
    SoftmaxFragmentState state1;

    MmaAcc out_acc0[kOutputFragments] = {};
    MmaAcc out_acc1[kOutputFragments] = {};

    load_query_tile<Config>(q_smem, q, tid, q0, Sq, Hq, b, hq);
    cp_async_commit_group();
    cp_async_wait_group<0>();

    const int64_t q_end = (q0 + BQ < Sq) ? (q0 + BQ) : Sq;
    const int64_t offset = Sk - Sq;
    const int64_t kv_end = causal ? (offset + q_end) : Sk;
    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2e;

    for (int64_t k0 = 0; k0 < kv_end; k0 += BK) {
        load_kv_tile<Config>(k_smem, v_smem, k, v, tid, k0, Sk, Hkv, b, hkv);
        cp_async_commit_group();
        cp_async_wait_group<0>();
        __syncthreads();

        MmaAcc scores0[kScoreFragments] = {};
        MmaAcc scores1[kScoreFragments] = {};
        compute_qk<Config>(scores0, scores1, q_smem, k_smem, warp, lane);

        const bool is_unmasked_tile =
            q0 + BQ <= Sq && k0 + BK <= Sk && (!causal || k0 + BK - 1 <= offset + q0);

        // Softmax→pack per tile so FP32 scores* dies before the other tile's softmax.
        MmaA prob0[BK / 16];
        MmaA prob1[BK / 16];
        const RescaleFactors alpha0 =
            update_online_softmax<Config>(scores0, state0, k0, fragment_col, qi00, qi01, Sq, Sk,
                                          offset, causal, is_unmasked_tile, scale_log2);
        pack_probabilities<Config>(scores0, prob0);
        const RescaleFactors alpha1 =
            update_online_softmax<Config>(scores1, state1, k0, fragment_col, qi10, qi11, Sq, Sk,
                                          offset, causal, is_unmasked_tile, scale_log2);
        pack_probabilities<Config>(scores1, prob1);

        accumulate_pv<Config>(out_acc0, out_acc1, prob0, prob1, v_smem, lane, alpha0, alpha1);

        __syncthreads();
    }

    normalize_and_store<Config>(out, out_acc0, out_acc1, state0, state1, fragment_col, qi00, qi01,
                                qi10, qi11, Sq, Hq, b, hq);
}

bool is_16byte_aligned(const Tensor& t) {
    if (t.numel() == 0) {
        return true;
    }
    return reinterpret_cast<uintptr_t>(t.data()) % 16 == 0;
}

void validate_attention_shapes(const Tensor& q, const Tensor& k, const Tensor& v, bool causal) {
    require_cuda_contiguous_floating(q, "q");
    require_cuda_contiguous_floating(k, "k");
    require_cuda_contiguous_floating(v, "v");

    if (!is_16byte_aligned(q) || !is_16byte_aligned(k) || !is_16byte_aligned(v)) {
        throw std::invalid_argument("flash_attention requires 16-byte aligned q/k/v data");
    }

    if (q.dtype() != k.dtype() || q.dtype() != v.dtype()) {
        throw std::invalid_argument("attention dtype mismatch");
    }
    if (q.shape().size() != 4 || k.shape().size() != 4 || v.shape().size() != 4) {
        throw std::invalid_argument("attention expects q/k/v[B,S,H,D]");
    }
    if (k.shape() != v.shape()) {
        throw std::invalid_argument("attention k and v shapes must match");
    }

    const int64_t B = q.size(0);
    const int64_t Sq = q.size(1);
    const int64_t Hq = q.size(2);
    const int64_t D = q.size(3);
    const int64_t Sk = k.size(1);
    const int64_t Hkv = k.size(2);

    if (k.size(0) != B) {
        throw std::invalid_argument("attention batch size mismatch");
    }
    if (k.size(3) != D) {
        throw std::invalid_argument("attention head dim mismatch");
    }
    if (D <= 0) {
        throw std::invalid_argument("attention requires D > 0");
    }
    if (Hq <= 0 || Hkv <= 0) {
        throw std::invalid_argument("attention requires positive head counts");
    }
    if (Hq % Hkv != 0) {
        throw std::invalid_argument("attention requires Hq % Hkv == 0");
    }
    if (Sk <= 0) {
        throw std::invalid_argument("attention requires Sk > 0");
    }
    if (causal && Sq > Sk) {
        throw std::invalid_argument("causal attention requires Sq <= Sk");
    }
}

template <typename T, int D>
void launch_flash_attention(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                            bool causal) {
    using Config = FlashAttentionConfig<T, D>;
    constexpr int BQ = Config::BQ;
    constexpr int BK = Config::BK;
    constexpr int Threads = Config::kThreads;
    constexpr int kSmemBytes = Config::kSharedMemoryBytes;

    static bool attrs_set = false;
    if (!attrs_set) {
        check_cuda(cudaFuncSetAttribute(flash_attention_mma_kernel<T, D, BQ, BK>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes),
                   "set max dynamic shared memory");
        check_cuda(cudaFuncSetAttribute(flash_attention_mma_kernel<T, D, BQ, BK>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared),
                   "set shared memory carveout");
        attrs_set = true;
    }

    const int64_t B = q.size(0);
    const int64_t Sq = q.size(1);
    const int64_t Sk = k.size(1);
    const int64_t Hq = q.size(2);
    const int64_t Hkv = k.size(2);

    const unsigned gx = static_cast<unsigned>((Sq + BQ - 1) / BQ);
    const unsigned gy = static_cast<unsigned>(Hq);
    const unsigned gz = static_cast<unsigned>(B);

    constexpr unsigned kMaxGridYZ = 65535u;
    if (gy == 0 || gz == 0 || gy > kMaxGridYZ || gz > kMaxGridYZ) {
        throw std::invalid_argument("flash_attention grid dimension out of range");
    }
    if (gx == 0) {
        throw std::invalid_argument("flash_attention requires Sq > 0");
    }

    const dim3 grid(gx, gy, gz);
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    flash_attention_mma_kernel<T, D, BQ, BK>
        <<<grid, Threads, static_cast<size_t>(kSmemBytes), get_cuda_context().stream()>>>(
            q.data<T>(), k.data<T>(), v.data<T>(), out.data<T>(), Sq, Sk, Hq, Hkv, causal, scale);
    check_cuda(cudaGetLastError(), "flash_attention_mma_kernel launch");
}

}  // namespace

Tensor flash_attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal) {
    LLM_PROFILE_FUNCTION();

    validate_attention_shapes(q, k, v, causal);

    const int64_t B = q.size(0);
    const int64_t Sq = q.size(1);
    const int64_t Hq = q.size(2);
    const int64_t D = q.size(3);

    if (Sq <= 0) {
        return Tensor({B, Sq, Hq, D}, q.dtype(), Device::Cuda);
    }
    if (D != 64 && D != 128) {
        throw std::invalid_argument("flash_attention requires D == 64 or 128");
    }
    if (q.dtype() != DType::FP16 && q.dtype() != DType::BF16) {
        throw std::invalid_argument("flash_attention requires FP16 or BF16");
    }

    Tensor out({B, Sq, Hq, D}, q.dtype(), Device::Cuda);
    dispatch_float(q.dtype(), [&]<typename T>() {
        if constexpr (std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>) {
            if (D == 64) {
                launch_flash_attention<T, 64>(q, k, v, out, causal);
            } else {
                launch_flash_attention<T, 128>(q, k, v, out, causal);
            }
        } else {
            throw std::invalid_argument("flash_attention unsupported dtype");
        }
    });
    return out;
}

}  // namespace llm
