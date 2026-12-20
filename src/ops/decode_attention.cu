#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/cuda/cuda_utils.cuh"
#include "llm/ops/detail/decode_attention.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

using detail::DecodeAttentionMode;
using detail::DecodeAttentionOptions;

constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kNumWarps = kBlockSize / kWarpSize;
static_assert(kBlockSize % kWarpSize == 0, "block size must be a multiple of warp size");

// Fallback partition size. Auto overrides it for the measured B=1 shapes.
// TODO: retune as B grows. The grid is (Hq, splits, B), so a fixed chunk
// oversubscribes SMs and changes the split count.
constexpr int kFlashDecodeChunkSize = 256;

// Two block_reduce_* calls each declare __shared__ float[kNumWarps].
constexpr size_t kBlockReduceSharedBytes = 2 * static_cast<size_t>(kNumWarps) * sizeof(float);

void require_packed_sequence(const Tensor& t, const char* name) {
    require_cuda(t, name);
    require_floating(t, name);
    if (t.shape().size() != 4) {
        throw std::invalid_argument(std::string(name) + " expects rank 4");
    }
    const size_t head_stride = static_cast<size_t>(t.size(3));
    const size_t time_stride = static_cast<size_t>(t.size(2)) * head_stride;
    if (t.stride(3) != 1 || t.stride(2) != head_stride || t.stride(1) != time_stride) {
        throw std::invalid_argument(std::string(name) + " requires packed [S,H,D]");
    }
}

bool can_use_decode_attention(int64_t B, int64_t Sq, int64_t Sk, int64_t Hq, int64_t Hkv,
                              int64_t D) {
    if (B < 1 || B > 65535 || Sq != 1) {
        return false;
    }
    if (Sk <= 0 || Sk > kDecodeAttentionMaxSeqLen) {
        return false;
    }
    if (Hq <= 0 || Hkv <= 0 || D <= 0 || Hq % Hkv != 0) {
        return false;
    }
    return true;
}

void check_decode_attention_shared_memory(size_t dynamic_bytes) {
    const size_t total = dynamic_bytes + kBlockReduceSharedBytes;
    const size_t limit = static_cast<size_t>(get_cuda_context().max_shared_memory_per_block());
    if (total > limit) {
        throw std::invalid_argument("decode_attention shared memory exceeds device limit");
    }
}

// max_kv_len is the K/V extent. position_ids, when set, selects a prefix of that extent.
// A position outside [0, max_kv_len) is 0; callers write NaN for that empty attention.
// Out-of-range positions are not clamped: append_decode_kv_cache skips those writes.
__device__ __forceinline__ int64_t get_kv_length(int64_t max_kv_len, const int32_t* position_ids,
                                                 int b) {
    if (position_ids == nullptr) {
        return max_kv_len;
    }
    const int64_t length = static_cast<int64_t>(position_ids[b]) + 1;
    if (length <= 0 || length > max_kv_len) {
        return 0;
    }
    return length;
}

template <typename T>
__device__ void store_nan(T* dst, int64_t n) {
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < n; i += blockDim.x) {
        dst[static_cast<size_t>(i)] = static_cast<T>(CUDART_NAN_F);
    }
}

template <typename T>
__device__ float load_as_float(const T* ptr, size_t i) {
    return static_cast<float>(ptr[i]);
}

// Generic fallback: runtime head_dim. QK is warp/token, PV is warp/token with D strided.
// TODO: FlashDecoding for runtime D (split KV across CTAs + merge), so non-specialized
// head dims keep long-context throughput without requiring a D=64/128/256 specialization.
template <typename T>
__global__ void decode_attention_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                        const T* __restrict__ v, T* __restrict__ out,
                                        int64_t max_kv_len, int64_t num_kv_heads, int64_t head_dim,
                                        int64_t gqa_ratio, float scale, size_t kv_batch_stride,
                                        const int32_t* __restrict__ position_ids) {
    extern __shared__ float scores[];
    const int hq = blockIdx.x;
    const int b = static_cast<int>(blockIdx.z);
    const int64_t seq_len = get_kv_length(max_kv_len, position_ids, b);
    const size_t bh =
        static_cast<size_t>(b) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(hq);
    if (seq_len == 0) {
        store_nan(out + bh * static_cast<size_t>(head_dim), head_dim);
        return;
    }
    const size_t kv_offset = static_cast<size_t>(blockIdx.z) * kv_batch_stride;
    k += kv_offset;
    v += kv_offset;
    const int64_t hkv = static_cast<int64_t>(hq) / gqa_ratio;

    const T* q_head = q + bh * static_cast<size_t>(head_dim);

    const size_t kv_head_stride = static_cast<size_t>(head_dim);
    const size_t kv_time_stride = static_cast<size_t>(num_kv_heads) * kv_head_stride;

    const int warp = static_cast<int>(threadIdx.x / kWarpSize);
    const int lane = threadIdx.x % kWarpSize;

    for (int64_t t = warp; t < seq_len; t += kNumWarps) {
        const T* k_head =
            k + static_cast<size_t>(t) * kv_time_stride + static_cast<size_t>(hkv) * kv_head_stride;

        float dot = 0.f;
        for (int64_t d = lane; d < head_dim; d += kWarpSize) {
            dot += load_as_float(q_head, static_cast<size_t>(d)) *
                   load_as_float(k_head, static_cast<size_t>(d));
        }
#pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
            dot += __shfl_down_sync(0xffffffffu, dot, offset);
        }
        if (lane == 0) {
            scores[static_cast<size_t>(t)] = dot * scale;
        }
    }
    __syncthreads();

    float max_val = -CUDART_INF_F;
    for (int64_t t = static_cast<int64_t>(threadIdx.x); t < seq_len; t += blockDim.x) {
        max_val = fmaxf(max_val, scores[static_cast<size_t>(t)]);
    }
    max_val = block_reduce_max<kBlockSize>(max_val);

    float sum = 0.f;
    for (int64_t t = static_cast<int64_t>(threadIdx.x); t < seq_len; t += blockDim.x) {
        const float e = expf(scores[static_cast<size_t>(t)] - max_val);
        scores[static_cast<size_t>(t)] = e;
        sum += e;
    }
    sum = block_reduce_sum<kBlockSize>(sum);
    const float inv_sum = 1.f / sum;
    __syncthreads();

    float* partial = scores + seq_len;
    for (int64_t d = lane; d < head_dim; d += kWarpSize) {
        float acc = 0.f;
        for (int64_t t = warp; t < seq_len; t += kNumWarps) {
            const T* v_head = v + static_cast<size_t>(t) * kv_time_stride +
                              static_cast<size_t>(hkv) * kv_head_stride;
            acc += scores[static_cast<size_t>(t)] * load_as_float(v_head, static_cast<size_t>(d));
        }
        partial[static_cast<size_t>(warp) * static_cast<size_t>(head_dim) +
                static_cast<size_t>(d)] = acc;
    }
    __syncthreads();

    T* out_head = out + bh * static_cast<size_t>(head_dim);
    for (int64_t d = static_cast<int64_t>(threadIdx.x); d < head_dim; d += blockDim.x) {
        float acc = 0.f;
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            acc += partial[static_cast<size_t>(w) * static_cast<size_t>(head_dim) +
                           static_cast<size_t>(d)];
        }
        out_head[static_cast<size_t>(d)] = static_cast<T>(acc * inv_sum);
    }
}

// Specialized: compile-time D, cached query, token-outer PV.
// SplitKV: blockIdx.y selects a KV chunk; write (m_c, l_c, u_c) to split_out.
// TODO: vectorized load/store.
template <typename T, int D, bool SplitKV, int ChunkSize = kFlashDecodeChunkSize>
__global__ void decode_attention_fixed_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                              const T* __restrict__ v, T* __restrict__ out,
                                              float* __restrict__ split_out, int64_t max_kv_len,
                                              int64_t num_kv_heads, int64_t gqa_ratio, float scale,
                                              size_t kv_batch_stride,
                                              const int32_t* __restrict__ position_ids) {
    static_assert(D % kWarpSize == 0, "D must be divisible by warp size");
    static_assert(ChunkSize > 0, "ChunkSize must be positive");
    constexpr int N = D / kWarpSize;

    extern __shared__ float scores[];
    const int hq = blockIdx.x;
    const int b = static_cast<int>(blockIdx.z);
    const size_t bh =
        static_cast<size_t>(b) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(hq);
    const size_t kv_offset = static_cast<size_t>(blockIdx.z) * kv_batch_stride;
    k += kv_offset;
    v += kv_offset;
    const int64_t hkv = static_cast<int64_t>(hq) / gqa_ratio;

    const int64_t full = get_kv_length(max_kv_len, position_ids, b);
    const int64_t start = SplitKV ? static_cast<int64_t>(blockIdx.y) * ChunkSize : 0;
    if (start >= full) {
        // Inactive splits leave scratch untouched. Merge reads only the valid prefix.
        // An empty attention has no split to write, so the single-CTA path stores NaN here.
        if constexpr (!SplitKV) {
            store_nan(out + bh * static_cast<size_t>(D), D);
        }
        return;
    }
    const int64_t limit = SplitKV ? static_cast<int64_t>(ChunkSize) : full - start;
    const int64_t remaining = full - start;
    const int64_t seq_len = remaining > limit ? limit : remaining;

    const T* q_head = q + bh * static_cast<size_t>(D);

    const size_t kv_time_stride = static_cast<size_t>(num_kv_heads) * static_cast<size_t>(D);
    k += static_cast<size_t>(start) * kv_time_stride;
    v += static_cast<size_t>(start) * kv_time_stride;

    const int warp = static_cast<int>(threadIdx.x / kWarpSize);
    const int lane = threadIdx.x % kWarpSize;

    float q_reg[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        q_reg[j] = load_as_float(q_head, static_cast<size_t>(lane + j * kWarpSize));
    }

    for (int64_t t = warp; t < seq_len; t += kNumWarps) {
        const T* k_head = k + static_cast<size_t>(t) * kv_time_stride +
                          static_cast<size_t>(hkv) * static_cast<size_t>(D);

        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int d = lane + j * kWarpSize;
            dot += q_reg[j] * load_as_float(k_head, static_cast<size_t>(d));
        }
#pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
            dot += __shfl_down_sync(0xffffffffu, dot, offset);
        }
        if (lane == 0) {
            scores[static_cast<size_t>(t)] = dot * scale;
        }
    }
    __syncthreads();

    float max_val = -CUDART_INF_F;
    for (int64_t t = static_cast<int64_t>(threadIdx.x); t < seq_len; t += blockDim.x) {
        max_val = fmaxf(max_val, scores[static_cast<size_t>(t)]);
    }
    max_val = block_reduce_max<kBlockSize>(max_val);

    float sum = 0.f;
    for (int64_t t = static_cast<int64_t>(threadIdx.x); t < seq_len; t += blockDim.x) {
        const float e = expf(scores[static_cast<size_t>(t)] - max_val);
        scores[static_cast<size_t>(t)] = e;
        sum += e;
    }
    sum = block_reduce_sum<kBlockSize>(sum);
    __syncthreads();

    float acc[N] = {};
    for (int64_t t = warp; t < seq_len; t += kNumWarps) {
        const T* v_head = v + static_cast<size_t>(t) * kv_time_stride +
                          static_cast<size_t>(hkv) * static_cast<size_t>(D);
        const float p = scores[static_cast<size_t>(t)];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int d = lane + j * kWarpSize;
            acc[j] += p * load_as_float(v_head, static_cast<size_t>(d));
        }
    }

    float* partial = scores + seq_len;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int d = lane + j * kWarpSize;
        partial[static_cast<size_t>(warp) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
            acc[j];
    }
    __syncthreads();

    float* dst = nullptr;
    if constexpr (SplitKV) {
        dst = split_out + (bh * static_cast<size_t>(gridDim.y) + static_cast<size_t>(blockIdx.y)) *
                              static_cast<size_t>(D + 2);
        if (threadIdx.x == 0) {
            dst[0] = max_val;
            dst[1] = sum;
        }
    }

    for (int d = static_cast<int>(threadIdx.x); d < D; d += kBlockSize) {
        float out_acc = 0.f;
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            out_acc +=
                partial[static_cast<size_t>(w) * static_cast<size_t>(D) + static_cast<size_t>(d)];
        }
        if constexpr (SplitKV) {
            // Unnormalized u_c; merge rescales by exp(m_c - m) / L.
            dst[2 + d] = out_acc;
        } else {
            out[bh * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                static_cast<T>(out_acc / sum);
        }
    }
}

// num_splits is the scratch stride, fixed from the K/V extent. active_splits is the loop bound.
template <typename T, int D, int ChunkSize>
__global__ void decode_attention_merge_kernel(const float* __restrict__ scratch,
                                              T* __restrict__ out, int num_splits,
                                              int64_t max_kv_len,
                                              const int32_t* __restrict__ position_ids) {
    const int hq = blockIdx.x;
    const int b = blockIdx.y;
    constexpr int stride = D + 2;
    const size_t bh =
        static_cast<size_t>(b) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(hq);
    const int64_t full = get_kv_length(max_kv_len, position_ids, b);
    const int active_splits = static_cast<int>((full + ChunkSize - 1) / ChunkSize);
    if (active_splits == 0) {
        store_nan(out + bh * static_cast<size_t>(D), D);
        return;
    }

    const float* src = scratch + bh * static_cast<size_t>(num_splits) * static_cast<size_t>(stride);

    extern __shared__ float alpha[];

    float m = -CUDART_INF_F;
    for (int c = static_cast<int>(threadIdx.x); c < active_splits; c += blockDim.x) {
        const float* p = src + static_cast<size_t>(c) * static_cast<size_t>(stride);
        m = fmaxf(m, p[0]);
    }
    m = block_reduce_max<kBlockSize>(m);

    float l = 0.f;
    for (int c = static_cast<int>(threadIdx.x); c < active_splits; c += blockDim.x) {
        const float* p = src + static_cast<size_t>(c) * static_cast<size_t>(stride);
        const float a = expf(p[0] - m);
        alpha[c] = a;
        l += a * p[1];
    }
    l = block_reduce_sum<kBlockSize>(l);
    const float inv_l = 1.f / l;
    __syncthreads();

    for (int d = static_cast<int>(threadIdx.x); d < D; d += blockDim.x) {
        float acc = 0.f;
        for (int c = 0; c < active_splits; ++c) {
            acc += alpha[c] * src[static_cast<size_t>(c) * static_cast<size_t>(stride) +
                                  static_cast<size_t>(2 + d)];
        }
        out[bh * static_cast<size_t>(D) + static_cast<size_t>(d)] = static_cast<T>(acc * inv_l);
    }
}

size_t decode_attention_dynamic_shared_bytes(int64_t seq_len, int64_t head_dim) {
    return (static_cast<size_t>(seq_len) +
            static_cast<size_t>(kNumWarps) * static_cast<size_t>(head_dim)) *
           sizeof(float);
}

template <typename T, int D>
void launch_decode_attention_single(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                                    const int32_t* position_ids) {
    const int64_t B = q.size(0);
    const int64_t Sk = k.size(1);
    const int64_t Hq = q.size(2);
    const int64_t Hkv = k.size(2);
    const int64_t G = Hq / Hkv;
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    const size_t shared_bytes = decode_attention_dynamic_shared_bytes(Sk, D);
    check_decode_attention_shared_memory(shared_bytes);

    cudaStream_t stream = get_cuda_context().stream();
    const dim3 batch_grid(static_cast<unsigned>(Hq), 1, static_cast<unsigned>(B));
    decode_attention_fixed_kernel<T, D, false><<<batch_grid, kBlockSize, shared_bytes, stream>>>(
        q.data<T>(), k.data<T>(), v.data<T>(), out.data<T>(), /*split_out=*/nullptr, Sk, Hkv, G,
        scale, k.stride(0), position_ids);
    check_cuda(cudaGetLastError(), "decode_attention_fixed_kernel launch");
}

template <typename T, int D, int ChunkSize>
void launch_decode_attention_split(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                                   const int32_t* position_ids) {
    const int64_t B = q.size(0);
    const int64_t Sk = k.size(1);
    const int64_t Hq = q.size(2);
    const int64_t Hkv = k.size(2);
    const int64_t G = Hq / Hkv;
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    const size_t kv_batch_stride = k.stride(0);
    cudaStream_t stream = get_cuda_context().stream();

    LLM_PROFILE_SCOPE("flash_decoding");
    // Grid is fixed to KV capacity so a captured graph can replay it. Partitions past
    // the valid length return without writing scratch; merge reads only that prefix.
    // Inactive CTAs were cheap for the measured shapes, so graphs are not bucketed by length.
    const int P = static_cast<int>((Sk - 1) / ChunkSize + 1);
    Tensor scratch({B, Hq, static_cast<int64_t>(P), D + 2}, DType::FP32, Device::Cuda);

    const size_t split_shared = decode_attention_dynamic_shared_bytes(ChunkSize, D);
    const size_t merge_shared = static_cast<size_t>(P) * sizeof(float);
    check_decode_attention_shared_memory(split_shared);
    check_decode_attention_shared_memory(merge_shared);

    const dim3 grid(static_cast<unsigned>(Hq), static_cast<unsigned>(P), static_cast<unsigned>(B));
    decode_attention_fixed_kernel<T, D, true, ChunkSize>
        <<<grid, kBlockSize, split_shared, stream>>>(q.data<T>(), k.data<T>(), v.data<T>(),
                                                     /*out=*/nullptr, scratch.data<float>(), Sk,
                                                     Hkv, G, scale, kv_batch_stride, position_ids);
    check_cuda(cudaGetLastError(), "split attention launch");

    const dim3 merge_grid(static_cast<unsigned>(Hq), static_cast<unsigned>(B));
    decode_attention_merge_kernel<T, D, ChunkSize>
        <<<merge_grid, kBlockSize, merge_shared, stream>>>(scratch.data<float>(), out.data<T>(), P,
                                                           Sk, position_ids);
    check_cuda(cudaGetLastError(), "attention merge launch");
}

// Tuned on B=1, Hq=32, Hkv=4 or 8, D=128, BF16. Boundaries near the cutoffs are provisional.
// Other shapes keep one CTA through 256 keys, then Split-KV chunk 256.
// kv_extent is the K/V extent, so a captured graph selects from capacity.
template <typename T>
DecodeAttentionOptions select_decode_attention_options(int64_t batch, int64_t kv_extent,
                                                       int64_t query_heads, int64_t kv_heads,
                                                       int64_t head_dim) {
    constexpr int64_t kSingleCtaLimit = 256;
    const bool tuned = std::is_same_v<T, __nv_bfloat16> && batch == 1 && query_heads == 32 &&
                       (kv_heads == 4 || kv_heads == 8) && head_dim == 128;
    if (tuned) {
        if (kv_extent < kSingleCtaLimit) {
            return {DecodeAttentionMode::SingleCTA, 0};
        }
        if (kv_extent <= 2048) {
            return {DecodeAttentionMode::SplitKV, 128};
        }
        if (kv_extent < 16384) {
            return {DecodeAttentionMode::SplitKV, 256};
        }
        return {DecodeAttentionMode::SplitKV, 512};
    }
    if (kv_extent <= kSingleCtaLimit) {
        return {DecodeAttentionMode::SingleCTA, 0};
    }
    return {DecodeAttentionMode::SplitKV, kFlashDecodeChunkSize};
}

template <typename T, int D>
void launch_decode_attention_fixed(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                                   const int32_t* position_ids, DecodeAttentionOptions options) {
    if (options.mode == DecodeAttentionMode::Auto) {
        options = select_decode_attention_options<T>(q.size(0), k.size(1), q.size(2), k.size(2), D);
    }
    if (options.mode == DecodeAttentionMode::SingleCTA) {
        launch_decode_attention_single<T, D>(q, k, v, out, position_ids);
        return;
    }

    switch (options.chunk_size) {
        case 128:
            launch_decode_attention_split<T, D, 128>(q, k, v, out, position_ids);
            return;
        case 256:
            launch_decode_attention_split<T, D, 256>(q, k, v, out, position_ids);
            return;
        case 512:
            launch_decode_attention_split<T, D, 512>(q, k, v, out, position_ids);
            return;
        case 1024:
            launch_decode_attention_split<T, D, 1024>(q, k, v, out, position_ids);
            return;
        default:
            throw std::invalid_argument("unsupported decode attention chunk size");
    }
}

template <typename T>
void launch_decode_attention(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                             const int32_t* position_ids, const DecodeAttentionOptions& options) {
    const int64_t D = q.size(3);
    if (D == 64) {
        launch_decode_attention_fixed<T, 64>(q, k, v, out, position_ids, options);
        return;
    }
    if (D == 128) {
        launch_decode_attention_fixed<T, 128>(q, k, v, out, position_ids, options);
        return;
    }
    // TODO: measure register pressure for D=256.
    if (D == 256) {
        launch_decode_attention_fixed<T, 256>(q, k, v, out, position_ids, options);
        return;
    }
    if (options.mode == DecodeAttentionMode::SplitKV) {
        throw std::invalid_argument("decode attention split requires head dim 64, 128, or 256");
    }

    const int64_t B = q.size(0);
    const int64_t Sk = k.size(1);
    const int64_t Hq = q.size(2);
    const int64_t Hkv = k.size(2);
    const int64_t G = Hq / Hkv;
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    // Shared memory follows the K/V extent. On the graph path that extent is the cache capacity.
    const size_t shared_bytes = decode_attention_dynamic_shared_bytes(Sk, D);
    check_decode_attention_shared_memory(shared_bytes);

    cudaStream_t stream = get_cuda_context().stream();
    const dim3 grid(static_cast<unsigned>(Hq), 1, static_cast<unsigned>(B));
    decode_attention_kernel<T><<<grid, kBlockSize, shared_bytes, stream>>>(
        q.data<T>(), k.data<T>(), v.data<T>(), out.data<T>(), Sk, Hkv, D, G, scale, k.stride(0),
        position_ids);
    check_cuda(cudaGetLastError(), "decode_attention_kernel launch");
}

}  // namespace

namespace detail {

Tensor decode_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                        const Tensor* position_ids, DecodeAttentionOptions options) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(q, "q");
    if (q.shape().size() != 4) {
        throw std::invalid_argument("q expects rank 4");
    }
    require_packed_sequence(k, "k");
    require_packed_sequence(v, "v");

    if (q.dtype() != k.dtype() || q.dtype() != v.dtype()) {
        throw std::invalid_argument("decode_attention dtype mismatch");
    }
    if (k.shape() != v.shape()) {
        throw std::invalid_argument("decode_attention k and v shapes must match");
    }
    if (k.stride(0) != v.stride(0)) {
        throw std::invalid_argument("KV batch stride mismatch");
    }

    const int64_t B = q.size(0);
    const int64_t Sq = q.size(1);
    const int64_t Hq = q.size(2);
    const int64_t D = q.size(3);
    const int64_t Sk = k.size(1);
    const int64_t Hkv = k.size(2);

    if (k.size(0) != B || k.size(3) != D) {
        throw std::invalid_argument("decode_attention shape mismatch");
    }
    if (!can_use_decode_attention(B, Sq, Sk, Hq, Hkv, D)) {
        throw std::invalid_argument("decode_attention preconditions not met");
    }
    const int32_t* positions = nullptr;
    if (position_ids != nullptr) {
        require_cuda_contiguous(*position_ids, "position_ids");
        if (position_ids->dtype() != DType::INT32 || position_ids->numel() != B) {
            throw std::invalid_argument("decode_attention position_ids must be INT32[B]");
        }
        positions = position_ids->data<int32_t>();
    }

    Tensor out({B, Sq, Hq, D}, q.dtype(), Device::Cuda);
    dispatch_float(q.dtype(), [&]<typename T>() {
        launch_decode_attention<T>(q, k, v, out, positions, options);
    });
    return out;
}

}  // namespace detail

Tensor decode_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                        const Tensor* position_ids) {
    return detail::decode_attention(q, k, v, position_ids, {});
}

}  // namespace llm
