#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/cuda_utils.cuh"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

constexpr unsigned kMaxGridY = 65535u;
constexpr unsigned kMaxGridZ = 65535u;

// Heuristic: match block size to pair count (D/2). Measure later for the real opt.
int rope_block_size(size_t half) {
    if (half <= 32) {
        return 32;
    }
    if (half <= 64) {
        return 64;
    }
    if (half <= 128) {
        return 128;
    }
    return 256;
}

// TODO: cache cos/sin over positions for reuse across layers.
template <typename T>
__global__ void rope_kernel(const T* __restrict__ x, const int32_t* __restrict__ position_ids,
                            T* __restrict__ y, size_t num_tokens, size_t H, size_t D, float theta) {
    const size_t half = D / 2;
    const size_t pair_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t pair0 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    // Outer pair: freq is independent of token/head. Middle token: angle/sincos
    // independent of head. Inner head: apply the same (c,s) across heads.
    for (size_t i = pair0; i < half; i += pair_stride) {
        const float freq = powf(theta, -2.f * static_cast<float>(i) / static_cast<float>(D));

        for (size_t token = blockIdx.y; token < num_tokens; token += gridDim.y) {
            const float angle = static_cast<float>(position_ids[token]) * freq;

            float s = 0.f;
            float c = 0.f;
            sincosf(angle, &s, &c);

            for (size_t head = blockIdx.z; head < H; head += gridDim.z) {
                const size_t offset = (token * H + head) * D;

                const float a = static_cast<float>(x[offset + i]);
                const float b = static_cast<float>(x[offset + i + half]);

                y[offset + i] = static_cast<T>(a * c - b * s);
                y[offset + i + half] = static_cast<T>(b * c + a * s);
            }
        }
    }
}

}  // namespace

Tensor rope(const Tensor& x, const Tensor& position_ids, float theta) {
    LLM_PROFILE_FUNCTION();

    if (!std::isfinite(theta) || theta <= 0.f) {
        throw std::invalid_argument("theta must be finite and positive");
    }

    require_cuda_contiguous_floating(x, "x");
    require_cuda_contiguous(position_ids, "position_ids");

    if (position_ids.dtype() != DType::INT32) {
        throw std::invalid_argument("position_ids must be INT32");
    }
    if (x.shape().size() != 4) {
        throw std::invalid_argument("rope expects x[B,S,H,D]");
    }
    if (position_ids.shape().size() != 2) {
        throw std::invalid_argument("rope expects position_ids[B,S]");
    }
    if (position_ids.size(0) != x.size(0) || position_ids.size(1) != x.size(1)) {
        throw std::invalid_argument("position_ids shape must match x batch and sequence");
    }

    const size_t B = static_cast<size_t>(x.size(0));
    const size_t S = static_cast<size_t>(x.size(1));
    const size_t H = static_cast<size_t>(x.size(2));
    const size_t D = static_cast<size_t>(x.size(3));
    if (D == 0 || (D % 2) != 0) {
        throw std::invalid_argument("rope requires positive even head dim");
    }

    Tensor y(x.shape(), x.dtype(), Device::Cuda);
    const size_t num_tokens = B * S;
    if (num_tokens == 0 || H == 0) {
        return y;
    }

    const size_t half = D / 2;
    const int block_size = rope_block_size(half);
    const dim3 block(static_cast<unsigned>(block_size));
    const dim3 grid(static_cast<unsigned>(elementwise_grid_size(half, block_size)),
                    static_cast<unsigned>(std::min(num_tokens, static_cast<size_t>(kMaxGridY))),
                    static_cast<unsigned>(std::min(H, static_cast<size_t>(kMaxGridZ))));

    dispatch_float(x.dtype(), [&]<typename T>() {
        rope_kernel<T><<<grid, block, 0, get_cuda_context().stream()>>>(
            x.data<T>(), position_ids.data<int32_t>(), y.data<T>(), num_tokens, H, D, theta);
        check_cuda(cudaGetLastError(), "rope_kernel launch");
    });

    return y;
}

}  // namespace llm
