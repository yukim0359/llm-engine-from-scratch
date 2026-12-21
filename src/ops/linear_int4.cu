#include <cstdint>
#include <stdexcept>

#include "llm/core/checked_cast.hpp"
#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/core/profiler.hpp"
#include "llm/cuda/cuda_utils.cuh"
#include "llm/cuda/int4_gemv.cuh"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpSize = cuda::kInt4WarpSize;
constexpr int kWarpsPerBlock = kBlockSize / kWarpSize;

static_assert(kBlockSize % kWarpSize == 0);

// One warp owns one output row. The row dot is shared with indexed INT4 GEMV.
template <typename T, typename TScale>
__global__ void int4_gemv_kernel(const T* __restrict__ x, const int32_t* __restrict__ packed,
                                 const TScale* __restrict__ scales, const T* __restrict__ bias,
                                 T* __restrict__ out, int64_t N, int64_t packs) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (n >= N) {
        return;
    }

    const int64_t groups = packs / cuda::kInt4WordsPerGroup;
    const float acc = cuda::int4_row_dot(x, packed + n * packs, scales + n * groups, packs);
    if (lane == 0) {
        float sum = acc;
        if (bias != nullptr) {
            sum += static_cast<float>(bias[n]);
        }
        out[n] = static_cast<T>(sum);
    }
}

Tensor int4_gemv(const Tensor& x, const Int4Weight& weight, const Tensor* bias, int64_t N,
                 int64_t packs) {
    auto output_shape = x.shape();
    output_shape.back() = N;
    Tensor y(std::move(output_shape), x.dtype(), Device::Cuda);

    const auto address = reinterpret_cast<uintptr_t>(x.data());
    if (address % static_cast<uintptr_t>(kVectorBytes) != 0) {
        throw std::invalid_argument("int4 gemv x is not 16-byte aligned");
    }

    const int grid = checked_int((N + kWarpsPerBlock - 1) / kWarpsPerBlock, "int4 gemv grid");
    cudaStream_t stream = get_cuda_context().stream();
    auto launch = [&]<typename T>() {
        dispatch_float(weight.scales.dtype(), [&]<typename TScale>() {
            const T* bias_ptr = bias == nullptr ? nullptr : bias->data<T>();
            int4_gemv_kernel<T, TScale><<<grid, kBlockSize, 0, stream>>>(
                x.data<T>(), weight.packed.data<int32_t>(), weight.scales.data<TScale>(), bias_ptr,
                y.data<T>(), N, packs);
            check_cuda(cudaGetLastError(), "int4 gemv launch");
        });
    };
    if (x.dtype() == DType::FP16) {
        launch.template operator()<__half>();
    } else if (x.dtype() == DType::BF16) {
        launch.template operator()<__nv_bfloat16>();
    } else {
        throw std::invalid_argument("int4 gemv requires FP16 or BF16");
    }
    return y;
}

}  // namespace

Tensor linear(const Tensor& x, const Int4Weight& weight, const Tensor* bias) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(x, "x");
    require_int4_weight(weight, "weight");
    if (x.shape().empty() || weight.packed.shape().size() != 2) {
        throw std::invalid_argument("linear expects x[...,K] and weight[N,K]");
    }

    const int64_t K = x.shape().back();
    const int64_t N = weight.packed.size(0);
    const int64_t packs = weight.packed.size(1);
    if (packs * kInt4ValuesPerWord != K) {
        throw std::invalid_argument("weight K does not match x K");
    }

    if (bias != nullptr) {
        require_cuda_contiguous_floating(*bias, "bias");
        if (bias->dtype() != x.dtype()) {
            throw std::invalid_argument("dtype mismatch");
        }
        if (bias->shape().size() != 1 || bias->size(0) != N) {
            throw std::invalid_argument("bias must have shape [N]");
        }
    }

    const int64_t M = x.numel() / static_cast<size_t>(K);
    if (M == 0) {
        auto output_shape = x.shape();
        output_shape.back() = N;
        return Tensor(std::move(output_shape), x.dtype(), Device::Cuda);
    }
    if (M == 1 && (x.dtype() == DType::FP16 || x.dtype() == DType::BF16)) {
        return int4_gemv(x, weight, bias, N, packs);
    }

    const Tensor dense = dequantize_int4(weight, x.dtype());
    return linear(x, dense, bias);
}

}  // namespace llm
