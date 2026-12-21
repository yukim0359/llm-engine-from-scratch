#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "llm/core/checked_cast.hpp"
#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/cuda/cuda_utils.cuh"
#include "llm/cuda/int4_utils.cuh"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kBlockSize / kWarpSize;
constexpr int kValuesPerWord = static_cast<int>(kInt4ValuesPerWord);
constexpr int kWordsPerGroup = static_cast<int>(kInt4SupportedGroupSize / kValuesPerWord);

static_assert(kBlockSize % kWarpSize == 0);
static_assert(kWordsPerGroup == 16);

// Eight FP16/BF16 activations, one 16-byte load.
template <typename T>
struct alignas(16) Activation8 {
    static_assert(sizeof(T) == 2);
    T v[kValuesPerWord];
};

template <typename T>
__device__ __forceinline__ Activation8<T> load_activation(const T* x, int64_t pack) {
    const uint4 raw = reinterpret_cast<const uint4*>(x)[pack];
    Activation8<T> out;
    memcpy(&out, &raw, sizeof(raw));
    return out;
}

// One warp owns one output row. Each packed word is expanded two INT4 values at a
// time through an FP16 bit pattern, then multiplied in FP32. The eight values
// share one scale, applied after the dot product.
template <typename T, typename TScale>
__global__ void int4_gemv_kernel(const T* __restrict__ x, const int32_t* __restrict__ packed,
                                 const TScale* __restrict__ scales, const T* __restrict__ bias,
                                 T* __restrict__ out, int64_t N, int64_t packs) {
    static_assert(sizeof(T) == 2);

    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (n >= N) {
        return;
    }

    const int64_t groups = packs / kWordsPerGroup;
    const int32_t* weight_row = packed + n * packs;
    const TScale* scale_row = scales + n * groups;

    float acc = 0.f;
    for (int64_t p = lane; p < packs; p += kWarpSize) {
        const uint32_t word = static_cast<uint32_t>(weight_row[p]);
        const uint32_t offset_binary = word ^ 0x88888888u;
        const float scale = static_cast<float>(scale_row[p / kWordsPerGroup]);
        const Activation8<T> xv = load_activation(x, p);
        float partial = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 q = cuda::unpack_int4_pair(offset_binary, i);
            partial += q.x * static_cast<float>(xv.v[i]);
            partial += q.y * static_cast<float>(xv.v[i + 4]);
        }
        acc += scale * partial;
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) {
            acc += static_cast<float>(bias[n]);
        }
        out[n] = static_cast<T>(acc);
    }
}

Tensor int4_gemv(const Tensor& x, const Int4Weight& weight, const Tensor* bias, int64_t N,
                 int64_t packs) {
    auto output_shape = x.shape();
    output_shape.back() = N;
    Tensor y(std::move(output_shape), x.dtype(), Device::Cuda);

    const auto address = reinterpret_cast<uintptr_t>(x.data());
    if (address % static_cast<uintptr_t>(kVectorBytes) != 0) {
        throw std::invalid_argument("int4 gemv x is not 16-byte aligned");
    }

    const int grid = checked_int((N + kWarpsPerBlock - 1) / kWarpsPerBlock, "int4 gemv grid");
    cudaStream_t stream = get_cuda_context().stream();
    auto launch = [&]<typename T>() {
        dispatch_float(weight.scales.dtype(), [&]<typename TScale>() {
            const T* bias_ptr = bias == nullptr ? nullptr : bias->data<T>();
            int4_gemv_kernel<T, TScale><<<grid, kBlockSize, 0, stream>>>(
                x.data<T>(), weight.packed.data<int32_t>(), weight.scales.data<TScale>(), bias_ptr,
                y.data<T>(), N, packs);
            check_cuda(cudaGetLastError(), "int4 gemv launch");
        });
    };
    if (x.dtype() == DType::FP16) {
        launch.template operator()<__half>();
    } else if (x.dtype() == DType::BF16) {
        launch.template operator()<__nv_bfloat16>();
    } else {
        throw std::invalid_argument("int4 gemv requires FP16 or BF16");
    }
    return y;
}

}  // namespace

Tensor linear(const Tensor& x, const Int4Weight& weight, const Tensor* bias) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(x, "x");
    require_int4_weight(weight, "weight");
    if (x.shape().empty() || weight.packed.shape().size() != 2) {
        throw std::invalid_argument("linear expects x[...,K] and weight[N,K]");
    }

    const int64_t K = x.shape().back();
    const int64_t N = weight.packed.size(0);
    const int64_t packs = weight.packed.size(1);
    if (packs * kInt4ValuesPerWord != K) {
        throw std::invalid_argument("weight K does not match x K");
    }

    if (bias != nullptr) {
        require_cuda_contiguous_floating(*bias, "bias");
        if (bias->dtype() != x.dtype()) {
            throw std::invalid_argument("dtype mismatch");
        }
        if (bias->shape().size() != 1 || bias->size(0) != N) {
            throw std::invalid_argument("bias must have shape [N]");
        }
    }

    const int64_t M = x.numel() / static_cast<size_t>(K);
    if (M == 0) {
        auto output_shape = x.shape();
        output_shape.back() = N;
        return Tensor(std::move(output_shape), x.dtype(), Device::Cuda);
    }
    if (M == 1 && (x.dtype() == DType::FP16 || x.dtype() == DType::BF16)) {
        return int4_gemv(x, weight, bias, N, packs);
    }

    const Tensor dense = dequantize_int4(weight, x.dtype());
    return linear(x, dense, bias);
}

}  // namespace llm
