#include <stdexcept>

#include "llm/core/checked_cast.hpp"
#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/cuda/cuda_utils.cuh"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

constexpr int kRouteBlockSize = 128;

struct Pick {
    float value;
    int index;
};

__device__ Pick better_pick(Pick a, Pick b) {
    if (a.value > b.value || (a.value == b.value && a.index < b.index)) {
        return a;
    }
    return b;
}

template <int Width = 32>
__device__ Pick warp_reduce_pick(Pick pick) {
    static_assert(Width > 0 && Width <= 32, "warp width must be in (0, 32]");
    static_assert((Width & (Width - 1)) == 0, "warp width must be a power of two");

#pragma unroll
    for (int offset = Width / 2; offset > 0; offset /= 2) {
        Pick other{
            __shfl_down_sync(0xffffffffu, pick.value, offset),
            __shfl_down_sync(0xffffffffu, pick.index, offset),
        };
        pick = better_pick(pick, other);
    }
    return pick;
}

// Returns the block-wide winner in thread 0 only. Smaller index wins a tie.
template <int BlockSize>
__device__ Pick block_reduce_pick(Pick pick) {
    static_assert(BlockSize % 32 == 0, "BlockSize must be a multiple of warp size");
    constexpr int kWarps = BlockSize / 32;
    static_assert(kWarps <= 32 && (kWarps & (kWarps - 1)) == 0,
                  "warp count must be a power of two");
    __shared__ Pick shared[kWarps];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    pick = warp_reduce_pick<32>(pick);
    if (lane == 0) {
        shared[warp] = pick;
    }
    __syncthreads();

    if (warp == 0) {
        pick = lane < kWarps ? shared[lane] : Pick{-CUDART_INF_F, 0x7fffffff};
        pick = warp_reduce_pick<kWarps>(pick);
    }
    return pick;
}

// One token per CTA. avail is masked to -inf as experts are selected.
// chosen holds the K selected logits in rank order.
template <typename T, int BlockSize>
__global__ void moe_route_kernel(const T* __restrict__ logits, int32_t* __restrict__ ids,
                                 T* __restrict__ weights, int M, int E, int K, bool normalize) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) {
        return;
    }

    extern __shared__ float smem[];
    float* logits_s = smem;
    float* avail = logits_s + E;
    float* chosen = avail + E;

    int local_bad = 0;
    for (int i = static_cast<int>(threadIdx.x); i < E; i += BlockSize) {
        const float value = static_cast<float>(logits[static_cast<size_t>(row) * E + i]);
        if (!isfinite(value)) {
            local_bad = 1;
        }
        logits_s[i] = value;
        avail[i] = value;
    }
    const bool bad = __syncthreads_or(local_bad);
    if (bad) {
        for (int k = static_cast<int>(threadIdx.x); k < K; k += BlockSize) {
            const size_t offset = static_cast<size_t>(row) * K + k;
            ids[offset] = k;
            weights[offset] = static_cast<T>(CUDART_NAN_F);
        }
        return;
    }

    for (int k = 0; k < K; ++k) {
        Pick local{-CUDART_INF_F, 0x7fffffff};
        for (int i = static_cast<int>(threadIdx.x); i < E; i += BlockSize) {
            local = better_pick(local, Pick{avail[i], i});
        }
        const Pick best = block_reduce_pick<BlockSize>(local);
        if (threadIdx.x == 0) {
            ids[static_cast<size_t>(row) * K + k] = best.index;
            chosen[k] = best.value;
            avail[best.index] = -CUDART_INF_F;
        }
        // Publishes the mask update and lets the next reduction reuse shared memory.
        __syncthreads();
    }

    const float max_value = chosen[0];

    float sum = 0.f;
    if (normalize) {
        for (int k = static_cast<int>(threadIdx.x); k < K; k += BlockSize) {
            sum += expf(chosen[k] - max_value);
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < E; i += BlockSize) {
            sum += expf(logits_s[i] - max_value);
        }
    }
    sum = block_reduce_sum<BlockSize>(sum);
    const float inv_sum = 1.f / sum;

    for (int k = static_cast<int>(threadIdx.x); k < K; k += BlockSize) {
        weights[static_cast<size_t>(row) * K + k] =
            static_cast<T>(expf(chosen[k] - max_value) * inv_sum);
    }
}

}  // namespace

RoutingResult moe_route(const Tensor& logits, int64_t top_k, bool normalize) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(logits, "logits");
    if (logits.shape().size() != 2) {
        throw std::invalid_argument("moe_route expects logits[M,E]");
    }
    if (top_k <= 0) {
        throw std::invalid_argument("top_k must be positive");
    }

    const int64_t M64 = logits.size(0);
    const int64_t E64 = logits.size(1);
    if (E64 <= 0) {
        throw std::invalid_argument("moe_route requires E > 0");
    }
    if (top_k > E64) {
        throw std::invalid_argument("top_k exceeds expert count");
    }

    const int M = checked_int(M64, "M");
    const int E = checked_int(E64, "E");
    const int K = checked_int(top_k, "top_k");

    RoutingResult result;
    result.expert_ids = Tensor({M64, top_k}, DType::INT32, Device::Cuda);
    result.weights = Tensor({M64, top_k}, logits.dtype(), Device::Cuda);
    if (M == 0) {
        return result;
    }

    const size_t smem_floats = static_cast<size_t>(E) * 2 + static_cast<size_t>(K);
    const size_t smem_bytes = smem_floats * sizeof(float);
    if (smem_bytes > static_cast<size_t>(get_cuda_context().max_shared_memory_per_block())) {
        throw std::invalid_argument("too many experts for moe_route");
    }

    const cudaStream_t stream = get_cuda_context().stream();
    dispatch_float(logits.dtype(), [&]<typename T>() {
        moe_route_kernel<T, kRouteBlockSize><<<M, kRouteBlockSize, smem_bytes, stream>>>(
            logits.data<T>(), result.expert_ids.data<int32_t>(), result.weights.data<T>(), M, E, K,
            normalize);
        check_cuda(cudaGetLastError(), "moe_route_kernel launch");
    });
    return result;
}

}  // namespace llm
