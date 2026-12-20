#include <stdexcept>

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
#pragma unroll
        for (int lane = 0; lane < kValuesPerWord; ++lane) {
            dst[lane] = static_cast<TOut>(scale * static_cast<float>(unpack_int4(word, lane)));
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
