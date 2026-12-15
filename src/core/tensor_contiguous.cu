#include <cstddef>
#include <stdexcept>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/core/tensor.hpp"
#include "llm/cuda/cuda_utils.cuh"

namespace llm {

namespace {

constexpr int kMaxRank = 8;

struct TensorLayout {
    int rank = 0;
    size_t shape[kMaxRank]{};
    size_t strides[kMaxRank]{};
};

// TODO: per-element rank-many 64-bit div/mod; reads can be uncoalesced (e.g. 2D
// transpose). Consider shared-memory tiling and dimension coalescing later.
__host__ __device__ size_t compute_offset(size_t index, const TensorLayout& layout) {
    size_t offset = 0;
    for (int d = layout.rank - 1; d >= 0; --d) {
        offset += (index % layout.shape[d]) * layout.strides[d];
        index /= layout.shape[d];
    }
    return offset;
}

TensorLayout make_layout(const std::vector<int64_t>& shape, const std::vector<size_t>& strides) {
    if (shape.size() != strides.size()) {
        throw std::invalid_argument("shape/strides rank mismatch");
    }
    if (shape.size() > static_cast<size_t>(kMaxRank)) {
        throw std::invalid_argument("tensor rank exceeds contiguous limit");
    }

    TensorLayout layout;
    layout.rank = static_cast<int>(shape.size());
    for (int i = 0; i < layout.rank; ++i) {
        layout.shape[i] = static_cast<size_t>(shape[static_cast<size_t>(i)]);
        layout.strides[i] = strides[static_cast<size_t>(i)];
    }
    return layout;
}

template <typename T>
__global__ void contiguous_kernel(const T* __restrict__ src, T* __restrict__ dst, size_t numel,
                                  TensorLayout layout) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
         i += stride) {
        dst[i] = src[compute_offset(i, layout)];
    }
}

template <typename T>
void copy_contiguous(const Tensor& src, Tensor& dst, const TensorLayout& layout) {
    const size_t n = src.numel();
    if (n == 0) {
        return;
    }

    const T* s = src.data<T>();
    T* d = dst.data<T>();

    if (src.device() == Device::Cpu) {
        for (size_t i = 0; i < n; ++i) {
            d[i] = s[compute_offset(i, layout)];
        }
        return;
    }

    constexpr int block = 256;
    contiguous_kernel<T>
        <<<elementwise_grid_size(n, block), block, 0, get_cuda_context().stream()>>>(s, d, n,
                                                                                     layout);
    check_cuda(cudaGetLastError(), "contiguous_kernel launch");
}

}  // namespace

Tensor Tensor::contiguous() const {
    LLM_PROFILE_FUNCTION();

    if (!storage_) {
        throw std::invalid_argument("undefined tensor");
    }
    if (is_contiguous()) {
        return *this;
    }

    const TensorLayout layout = make_layout(shape_, strides_);
    Tensor result(shape_, dtype_, device());

    dispatch_dtype(dtype_, [&]<typename T>() { copy_contiguous<T>(*this, result, layout); });
    return result;
}

}  // namespace llm
