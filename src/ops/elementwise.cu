#include <stdexcept>

#include "cuda_check.hpp"
#include "cuda_context.hpp"
#include "cuda_utils.cuh"
#include "dtype_dispatch.hpp"
#include "ops.hpp"  // IWYU pragma: keep
#include "tensor.hpp"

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

void check_unary_input(const Tensor& x) {
    if (x.device() != Device::Cuda) {
        throw std::invalid_argument("elementwise expects CUDA tensors");
    }
    if (!x.is_contiguous()) {
        throw std::invalid_argument("requires contiguous tensor");
    }
    if (x.dtype() != DType::FP32 && x.dtype() != DType::FP16 && x.dtype() != DType::BF16) {
        throw std::invalid_argument("unsupported elementwise dtype");
    }
}

void check_binary_inputs(const Tensor& x, const Tensor& y) {
    check_unary_input(x);
    check_unary_input(y);

    if (x.dtype() != y.dtype()) {
        throw std::invalid_argument("elementwise dtype mismatch");
    }
    if (x.shape() != y.shape()) {
        throw std::invalid_argument("elementwise shape mismatch");
    }
}

template <typename Op>
Tensor binary_op(const Tensor& x, const Tensor& y, Op op) {
    check_binary_inputs(x, y);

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
    check_unary_input(x);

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
    return binary_op(x, y, AddOp{});
}

Tensor mul(const Tensor& x, const Tensor& y) {
    return binary_op(x, y, MulOp{});
}

// TODO: fuse as swiglu(gate, up) = silu(gate) * up in one kernel
Tensor silu(const Tensor& x) {
    return unary_op(x, SiluOp{});
}
