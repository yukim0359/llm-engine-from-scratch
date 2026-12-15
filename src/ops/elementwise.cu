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

struct AddOp {
    __device__ float operator()(float a, float b) const { return a + b; }
};

struct MulOp {
    __device__ float operator()(float a, float b) const { return a * b; }
};

struct SiluOp {
    __device__ float operator()(float x) const { return x / (1.f + expf(-x)); }
};

template <typename T, typename Op>
__global__ void binary_kernel(const T* __restrict__ x, const T* __restrict__ y, T* __restrict__ out,
                              size_t n, Op op) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        out[i] = static_cast<T>(op(static_cast<float>(x[i]), static_cast<float>(y[i])));
    }
}

template <typename T, typename Op>
__global__ void unary_kernel(const T* __restrict__ x, T* __restrict__ out, size_t n, Op op) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        out[i] = static_cast<T>(op(static_cast<float>(x[i])));
    }
}

template <typename Op>
Tensor binary_op(const Tensor& x, const Tensor& y, Op op) {
    require_cuda_contiguous_floating(x, "x");
    require_cuda_contiguous_floating(y, "y");
    if (x.dtype() != y.dtype()) {
        throw std::invalid_argument("dtype mismatch");
    }
    if (x.shape() != y.shape()) {
        throw std::invalid_argument("shape mismatch");
    }

    Tensor out(x.shape(), x.dtype(), Device::Cuda);
    const size_t n = x.numel();
    if (n == 0) {
        return out;
    }

    dispatch_float(x.dtype(), [&]<typename T>() {
        binary_kernel<T, Op>
            <<<elementwise_grid_size(n, kBlockSize), kBlockSize, 0, get_cuda_context().stream()>>>(
                x.data<T>(), y.data<T>(), out.data<T>(), n, op);
        check_cuda(cudaGetLastError(), "binary_kernel launch");
    });
    return out;
}

template <typename Op>
Tensor unary_op(const Tensor& x, Op op) {
    require_cuda_contiguous_floating(x, "x");

    Tensor out(x.shape(), x.dtype(), Device::Cuda);
    const size_t n = x.numel();
    if (n == 0) {
        return out;
    }

    dispatch_float(x.dtype(), [&]<typename T>() {
        unary_kernel<T, Op>
            <<<elementwise_grid_size(n, kBlockSize), kBlockSize, 0, get_cuda_context().stream()>>>(
                x.data<T>(), out.data<T>(), n, op);
        check_cuda(cudaGetLastError(), "unary_kernel launch");
    });
    return out;
}

template <typename T>
__global__ void swiglu_kernel(const T* __restrict__ x, T* __restrict__ y, size_t numel, size_t I) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < numel;
         idx += stride) {
        const size_t row = idx / I;
        const size_t col = idx % I;
        const size_t base = row * (2 * I);

        const float gate = static_cast<float>(x[base + col]);
        const float up = static_cast<float>(x[base + I + col]);
        y[idx] = static_cast<T>(SiluOp{}(gate)*up);
    }
}

}  // namespace

Tensor add(const Tensor& x, const Tensor& y) {
    LLM_PROFILE_FUNCTION();
    return binary_op(x, y, AddOp{});
}

Tensor mul(const Tensor& x, const Tensor& y) {
    LLM_PROFILE_FUNCTION();
    return binary_op(x, y, MulOp{});
}

Tensor silu(const Tensor& x) {
    LLM_PROFILE_FUNCTION();
    return unary_op(x, SiluOp{});
}

Tensor swiglu(const Tensor& x) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(x, "x");

    if (x.shape().empty()) {
        throw std::invalid_argument("swiglu requires rank >= 1");
    }

    const int64_t K = x.shape().back();
    if (K <= 0 || K % 2 != 0) {
        throw std::invalid_argument("swiglu requires positive even last dimension");
    }

    const int64_t I = K / 2;
    auto shape = x.shape();
    shape.back() = I;

    Tensor y(shape, x.dtype(), Device::Cuda);
    if (y.numel() == 0) {
        return y;
    }

    dispatch_float(x.dtype(), [&]<typename T>() {
        swiglu_kernel<T><<<elementwise_grid_size(y.numel(), kBlockSize), kBlockSize, 0,
                           get_cuda_context().stream()>>>(x.data<T>(), y.data<T>(), y.numel(),
                                                          static_cast<size_t>(I));
        check_cuda(cudaGetLastError(), "swiglu_kernel launch");
    });

    return y;
}

}  // namespace llm
