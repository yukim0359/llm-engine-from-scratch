#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/cuda/cuda_utils.cuh"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

constexpr int kBlockSize = 256;
constexpr int kValuesPerWord = static_cast<int>(kInt4ValuesPerWord);
constexpr int kWordsPerGroup = static_cast<int>(kInt4SupportedGroupSize / kValuesPerWord);

__device__ int unpack_int4(uint32_t packed, int lane) {
    const int q = static_cast<int>((packed >> static_cast<unsigned>(4 * lane)) & 0xfu);
    return q >= 8 ? q - 16 : q;
}

template <typename T>
__device__ __forceinline__ uint16_t bits16(T value) {
    if constexpr (std::is_same_v<T, __half>) {
        return __half_as_ushort(value);
    } else {
        static_assert(std::is_same_v<T, __nv_bfloat16>);
        return __bfloat16_as_ushort(value);
    }
}

template <typename T>
__device__ __forceinline__ uint32_t dequantize_pair(uint32_t word, int lane, float scale) {
    const T lo = static_cast<T>(scale * static_cast<float>(unpack_int4(word, lane)));
    const T hi = static_cast<T>(scale * static_cast<float>(unpack_int4(word, lane + 1)));
    return static_cast<uint32_t>(bits16(lo)) | (static_cast<uint32_t>(bits16(hi)) << 16);
}

template <typename TOut, typename TScale>
__global__ void dequantize_int4_kernel(const int32_t* __restrict__ packed,
                                       const TScale* __restrict__ scales, TOut* __restrict__ out,
                                       size_t words) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
         i += stride) {
        const uint32_t word = static_cast<uint32_t>(packed[i]);
        const float scale = static_cast<float>(scales[i / kWordsPerGroup]);
        TOut* dst = out + i * static_cast<size_t>(kValuesPerWord);
        if constexpr (sizeof(TOut) == 2) {
            const uint4 values = make_uint4(
                dequantize_pair<TOut>(word, 0, scale), dequantize_pair<TOut>(word, 2, scale),
                dequantize_pair<TOut>(word, 4, scale), dequantize_pair<TOut>(word, 6, scale));
            store_16b(dst, values);
        } else {
#pragma unroll
            for (int lane = 0; lane < kValuesPerWord; ++lane) {
                dst[lane] = static_cast<TOut>(scale * static_cast<float>(unpack_int4(word, lane)));
            }
        }
    }
}

}  // namespace

Tensor dequantize_int4(const Int4Weight& weight, DType dtype) {
    LLM_PROFILE_FUNCTION();

    require_int4_weight(weight, "int4 weight");
    if (!is_float_dtype(dtype)) {
        throw std::invalid_argument("dequantize_int4 dtype must be floating-point");
    }

    const int64_t columns = weight.packed.shape().back() * kInt4ValuesPerWord;

    auto out_shape = weight.packed.shape();
    out_shape.back() = columns;
    Tensor out(std::move(out_shape), dtype, Device::Cuda);
    if (dtype == DType::FP16 || dtype == DType::BF16) {
        const auto address = reinterpret_cast<uintptr_t>(out.data());
        if (address % static_cast<uintptr_t>(kVectorBytes) != 0) {
            throw std::invalid_argument("dequantize_int4 output is not 16-byte aligned");
        }
    }
    const size_t words = weight.packed.numel();
    if (words == 0) {
        return out;
    }

    cudaStream_t stream = get_cuda_context().stream();
    dispatch_float(dtype, [&]<typename Tout>() {
        dispatch_float(weight.scales.dtype(), [&]<typename Tscale>() {
            dequantize_int4_kernel<Tout, Tscale>
                <<<elementwise_grid_size(words, kBlockSize), kBlockSize, 0, stream>>>(
                    weight.packed.data<int32_t>(), weight.scales.data<Tscale>(), out.data<Tout>(),
                    words);
            check_cuda(cudaGetLastError(), "dequantize_int4 launch");
        });
    });
    return out;
}

}  // namespace llm
