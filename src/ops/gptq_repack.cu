#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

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
constexpr uint32_t kSignFlip = 0x88888888u;

int64_t size_from_end(const Tensor& t, int offset) {
    return t.size(static_cast<int>(t.shape().size()) - offset);
}

std::vector<int64_t> leading_dims(const Tensor& t) {
    if (t.shape().size() < 2) {
        throw std::invalid_argument("gptq repack expects rank >= 2");
    }
    return {t.shape().begin(), t.shape().end() - 2};
}

bool same_leading(const Tensor& a, const Tensor& b) {
    if (a.shape().size() != b.shape().size()) {
        return false;
    }
    for (size_t i = 0; i + 2 < a.shape().size(); ++i) {
        if (a.shape()[i] != b.shape()[i]) {
            return false;
        }
    }
    return true;
}

void require_zero_point_8(const std::vector<int32_t>& qzeros, GPTQFormat format) {
    uint32_t expected = 0;
    switch (format) {
        case GPTQFormat::V1:
            expected = 0x77777777u;
            break;
        case GPTQFormat::V2:
            expected = 0x88888888u;
            break;
        default:
            throw std::invalid_argument("unsupported gptq format");
    }
    for (int32_t word : qzeros) {
        if (static_cast<uint32_t>(word) != expected) {
            throw std::invalid_argument("gptq repack requires zero point 8");
        }
    }
}

void require_contiguous_groups(const std::vector<int32_t>& g_idx, int64_t columns) {
    for (size_t i = 0; i < g_idx.size(); ++i) {
        const size_t c = i % static_cast<size_t>(columns);
        if (g_idx[i] != static_cast<int64_t>(c / static_cast<size_t>(kInt4SupportedGroupSize))) {
            throw std::invalid_argument("gptq repack requires contiguous groups");
        }
    }
}

template <typename T, bool FlipSign>
__global__ void repack_transpose_kernel(const T* __restrict__ in, T* __restrict__ out, size_t numel,
                                        size_t rows, size_t cols) {
    const size_t matrix = rows * cols;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
         i += stride) {
        const size_t b = i / matrix;
        const size_t r = (i % matrix) / cols;
        const size_t c = i % cols;
        T value = in[i];
        if constexpr (FlipSign) {
            value = static_cast<T>(static_cast<uint32_t>(value) ^ kSignFlip);
        }
        out[b * matrix + c * rows + r] = value;
    }
}

}  // namespace

Int4Weight repack_gptq(const Tensor& qweight, const Tensor& qzeros, const Tensor& scales,
                       const Tensor& g_idx, int64_t group_size, GPTQFormat format) {
    LLM_PROFILE_FUNCTION();

    if (group_size != kInt4SupportedGroupSize) {
        throw std::invalid_argument("gptq repack requires group size 128");
    }
    require_cuda_contiguous(qweight, "qweight");
    require_cuda_contiguous(qzeros, "qzeros");
    require_cuda_contiguous(scales, "scales");
    require_cuda_contiguous(g_idx, "g_idx");
    if (qweight.dtype() != DType::INT32 || qzeros.dtype() != DType::INT32 ||
        g_idx.dtype() != DType::INT32) {
        throw std::invalid_argument("gptq packed tensors must be INT32");
    }
    if (scales.dtype() != DType::FP16 && scales.dtype() != DType::BF16) {
        throw std::invalid_argument("gptq scales must be FP16 or BF16");
    }
    if (qweight.shape().size() < 2 || !same_leading(qweight, qzeros) ||
        !same_leading(qweight, scales)) {
        throw std::invalid_argument("gptq repack shape mismatch");
    }

    const int64_t packs = size_from_end(qweight, 2);
    const int64_t out_features = size_from_end(qweight, 1);
    if (packs <= 0 || out_features <= 0 || out_features % kInt4ValuesPerWord != 0 ||
        packs > std::numeric_limits<int64_t>::max() / kInt4ValuesPerWord ||
        (packs * kInt4ValuesPerWord) % kInt4SupportedGroupSize != 0) {
        throw std::invalid_argument("gptq repack shape mismatch");
    }
    const int64_t columns = packs * kInt4ValuesPerWord;
    const int64_t groups = columns / kInt4SupportedGroupSize;
    if (size_from_end(qzeros, 2) != groups ||
        size_from_end(qzeros, 1) != out_features / kInt4ValuesPerWord ||
        size_from_end(scales, 2) != groups || size_from_end(scales, 1) != out_features) {
        throw std::invalid_argument("gptq repack shape mismatch");
    }

    const std::vector<int64_t> leading = leading_dims(qweight);
    const bool shared_g_idx = g_idx.shape().size() == 1 && g_idx.size(0) == columns;
    const bool batched_g_idx = g_idx.shape().size() + 1 == qweight.shape().size() &&
                               size_from_end(g_idx, 1) == columns &&
                               std::equal(leading.begin(), leading.end(), g_idx.shape().begin());
    if (!shared_g_idx && !batched_g_idx) {
        throw std::invalid_argument("gptq repack shape mismatch");
    }

    require_zero_point_8(qzeros.to_host<int32_t>(), format);
    require_contiguous_groups(g_idx.to_host<int32_t>(), columns);

    auto packed_shape = qweight.shape();
    std::iter_swap(packed_shape.end() - 2, packed_shape.end() - 1);
    auto scale_shape = scales.shape();
    std::iter_swap(scale_shape.end() - 2, scale_shape.end() - 1);

    Int4Weight weight;
    weight.packed = Tensor(std::move(packed_shape), DType::INT32, Device::Cuda);
    weight.scales = Tensor(std::move(scale_shape), scales.dtype(), Device::Cuda);
    weight.group_size = group_size;

    const size_t weight_words = qweight.numel();
    const size_t scale_values = scales.numel();
    if (weight_words == 0) {
        return weight;
    }

    cudaStream_t stream = get_cuda_context().stream();
    repack_transpose_kernel<int32_t, true>
        <<<elementwise_grid_size(weight_words, kBlockSize), kBlockSize, 0, stream>>>(
            qweight.data<int32_t>(), weight.packed.data<int32_t>(), weight_words,
            static_cast<size_t>(packs), static_cast<size_t>(out_features));
    check_cuda(cudaGetLastError(), "gptq qweight repack launch");

    dispatch_float(scales.dtype(), [&]<typename T>() {
        repack_transpose_kernel<T, false>
            <<<elementwise_grid_size(scale_values, kBlockSize), kBlockSize, 0, stream>>>(
                scales.data<T>(), weight.scales.data<T>(), scale_values,
                static_cast<size_t>(groups), static_cast<size_t>(out_features));
        check_cuda(cudaGetLastError(), "gptq scale transpose launch");
    });
    return weight;
}

}  // namespace llm
