#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/tensor.hpp"
#include "llm/cuda/cuda_utils.cuh"

namespace llm {

namespace {

template <typename Src, typename Dst>
__host__ __device__ Dst cast_value(Src value) {
    return static_cast<Dst>(static_cast<float>(value));
}

template <typename Src, typename Dst>
__global__ void cast_kernel(const Src* src, Dst* dst, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        dst[i] = cast_value<Src, Dst>(src[i]);
    }
}

template <typename Src, typename Dst>
void cast_elements(const Tensor& src, Tensor& dst) {
    const size_t n = src.numel();
    if (n == 0) {
        return;
    }

    const Src* s = src.data<Src>();
    Dst* d = dst.data<Dst>();

    if (src.device() == Device::Cpu) {
        for (size_t i = 0; i < n; ++i) {
            d[i] = cast_value<Src, Dst>(s[i]);
        }
    } else {
        constexpr int block = 256;
        cast_kernel<Src, Dst>
            <<<elementwise_grid_size(n, block), block, 0, get_cuda_context().stream()>>>(s, d, n);
        check_cuda(cudaGetLastError(), "cast_kernel launch");
    }
}

}  // namespace

Tensor Tensor::cast_to(DType dtype) const {
    if (!is_contiguous()) {
        return contiguous().cast_to(dtype);
    }

    return dispatch_float(dtype_, [&]<typename Src>() {
        return dispatch_float(dtype, [&]<typename Dst>() {
            Tensor result(shape_, dtype, device());
            cast_elements<Src, Dst>(*this, result);
            return result;
        });
    });
}

}  // namespace llm
