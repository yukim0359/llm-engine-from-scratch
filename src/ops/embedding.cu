#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include "cuda_check.hpp"
#include "cuda_context.hpp"
#include "cuda_utils.cuh"
#include "dtype_dispatch.hpp"
#include "ops.hpp"  // IWYU pragma: keep
#include "tensor.hpp"

namespace {

constexpr int kBlockSize = 256;
constexpr unsigned kMaxGridY = 65535u;

template <typename T>
__global__ void embedding_kernel(const int32_t* __restrict__ ids, const T* __restrict__ weight,
                                 T* __restrict__ out, size_t num_tokens, size_t V, size_t D) {
    // Stride both axes: grid.x may be capped (e.g. 4096), and grid.y at 65535.
    const size_t col_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t col0 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    for (size_t row = blockIdx.y; row < num_tokens; row += gridDim.y) {
        const int32_t token = ids[row];
        if (token < 0 || static_cast<size_t>(token) >= V) {
            __trap();
        }
        for (size_t col = col0; col < D; col += col_stride) {
            out[row * D + col] = weight[static_cast<size_t>(token) * D + col];
        }
    }
}

}  // namespace

Tensor embedding(const Tensor& ids, const Tensor& weight) {
    if (ids.device() != Device::Cuda || weight.device() != Device::Cuda) {
        throw std::invalid_argument("embedding expects CUDA tensors");
    }
    if (!ids.is_contiguous() || !weight.is_contiguous()) {
        throw std::invalid_argument("requires contiguous tensor");
    }
    if (ids.dtype() != DType::INT32) {
        throw std::invalid_argument("embedding ids must be INT32");
    }
    if (weight.dtype() != DType::FP32 && weight.dtype() != DType::FP16 &&
        weight.dtype() != DType::BF16) {
        throw std::invalid_argument("unsupported embedding weight dtype");
    }
    if (ids.shape().empty() || weight.shape().size() != 2) {
        throw std::invalid_argument("embedding expects ids[...] and weight[V,D]");
    }

    const size_t V = static_cast<size_t>(weight.size(0));
    const size_t D = static_cast<size_t>(weight.size(1));
    const size_t num_tokens = ids.numel();

    auto output_shape = ids.shape();
    output_shape.push_back(static_cast<int64_t>(D));
    Tensor out(std::move(output_shape), weight.dtype(), Device::Cuda);

    if (num_tokens == 0 || D == 0) {
        return out;
    }

    const dim3 block(static_cast<unsigned>(kBlockSize));
    const dim3 grid(static_cast<unsigned>(elementwise_grid_size(D, kBlockSize)),
                    static_cast<unsigned>(std::min(num_tokens, static_cast<size_t>(kMaxGridY))));

    dispatch_float(weight.dtype(), [&]<typename T>() {
        embedding_kernel<T><<<grid, block, 0, get_cuda_context().stream()>>>(
            ids.data<int32_t>(), weight.data<T>(), out.data<T>(), num_tokens, V, D);
        check_cuda(cudaGetLastError(), "embedding_kernel launch");
    });

    return out;
}
