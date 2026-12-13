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

}  // namespace

Tensor add(const Tensor& x, const Tensor& y) {
    LLM_PROFILE_FUNCTION();
    return binary_op(x, y, AddOp{});
}

Tensor mul(const Tensor& x, const Tensor& y) {
    LLM_PROFILE_FUNCTION();
    return binary_op(x, y, MulOp{});
}

// TODO: fuse as swiglu(gate, up) = silu(gate) * up in one kernel
Tensor silu(const Tensor& x) {
    LLM_PROFILE_FUNCTION();
    return unary_op(x, SiluOp{});
}

}  // namespace llm
