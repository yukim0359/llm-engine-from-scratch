#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>

#include "cuda_check.hpp"
#include "cuda_context.hpp"
#include "dtype_dispatch.hpp"
#include "tensor.hpp"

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
        const int grid =
            static_cast<int>(std::min<size_t>((n + static_cast<size_t>(block) - 1) / block, 4096));
        cast_kernel<Src, Dst><<<grid, block, 0, get_cuda_context().stream()>>>(s, d, n);
        check_cuda(cudaGetLastError(), "cast_kernel launch");
    }
}

}  // namespace

Tensor Tensor::cast_to(DType dtype) const {
    if (!is_contiguous()) {
        throw std::invalid_argument("requires contiguous tensor");
    }

    return dispatch_float(dtype_, [&]<typename Src>() {
        return dispatch_float(dtype, [&]<typename Dst>() {
            Tensor result(shape_, dtype, device());
            cast_elements<Src, Dst>(*this, result);
            return result;
        });
    });
}
