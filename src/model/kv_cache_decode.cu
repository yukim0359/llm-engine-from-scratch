#include <cstdint>
#include <limits>
#include <stdexcept>

#include "llm/core/checked_cast.hpp"
#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/dtype_dispatch.hpp"
#include "llm/model/kv_cache.hpp"
#include "llm/ops/op_checks.hpp"

namespace llm {

namespace {

constexpr int kBlockSize = 256;

template <typename T>
__global__ void append_decode_kv_kernel(const T* __restrict__ k, const T* __restrict__ v,
                                        T* __restrict__ key_cache, T* __restrict__ value_cache,
                                        const int32_t* __restrict__ position_ids, int hidden,
                                        int capacity) {
    const int b = static_cast<int>(blockIdx.x);
    const int pos = position_ids[b];
    if (pos < 0 || pos >= capacity) {
        return;
    }

    const size_t src = static_cast<size_t>(b) * static_cast<size_t>(hidden);
    const size_t dst =
        (static_cast<size_t>(b) * static_cast<size_t>(capacity) + static_cast<size_t>(pos)) *
        static_cast<size_t>(hidden);
    for (int64_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        key_cache[dst + static_cast<size_t>(i)] = k[src + static_cast<size_t>(i)];
        value_cache[dst + static_cast<size_t>(i)] = v[src + static_cast<size_t>(i)];
    }
}

__global__ void increment_int32_kernel(int32_t* values, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        values[i] += 1;
    }
}

}  // namespace

void append_decode_kv_cache(LayerKVCache& cache, const Tensor& k, const Tensor& v,
                            const Tensor& position_ids) {
    if (k.shape().size() != 4 || v.shape() != k.shape()) {
        throw std::invalid_argument("append_decode_kv_cache expects k/v[B,1,Hkv,D]");
    }
    if (k.size(1) != 1) {
        throw std::invalid_argument("append_decode_kv_cache expects query length 1");
    }
    if (k.dtype() != v.dtype() || k.device() != Device::Cuda || v.device() != Device::Cuda) {
        throw std::invalid_argument("append_decode_kv_cache requires matching CUDA k and v");
    }
    if (!k.is_contiguous() || !v.is_contiguous()) {
        throw std::invalid_argument("append_decode_kv_cache requires contiguous k and v");
    }
    require_cuda_contiguous(position_ids, "position_ids");
    if (position_ids.dtype() != DType::INT32) {
        throw std::invalid_argument("position_ids must be INT32");
    }

    const int64_t B = k.size(0);
    const int64_t Hkv = k.size(2);
    const int64_t D = k.size(3);
    const int64_t capacity = cache.key.size(1);
    if (cache.key.shape().size() != 4 || cache.value.shape() != cache.key.shape() ||
        cache.key.dtype() != k.dtype() || cache.value.dtype() != k.dtype() ||
        !cache.key.is_contiguous() || !cache.value.is_contiguous()) {
        throw std::invalid_argument("append_decode_kv_cache cache mismatch");
    }
    if (cache.key.size(0) != B || cache.key.size(2) != Hkv || cache.key.size(3) != D ||
        cache.value.size(0) != B || cache.value.size(1) != capacity) {
        throw std::invalid_argument("append_decode_kv_cache shape mismatch");
    }
    if (position_ids.numel() != B) {
        throw std::invalid_argument("position_ids must contain one index per batch row");
    }
    if (B == 0) {
        return;
    }
    if (Hkv <= 0 || D <= 0 || capacity <= 0) {
        throw std::invalid_argument("append_decode_kv_cache shape is out of range");
    }
    if (Hkv > std::numeric_limits<int64_t>::max() / D) {
        throw std::overflow_error("Hkv * D does not fit in int");
    }
    // Grid x extends to INT32_MAX. 65535 is the y/z limit.
    const int batch = checked_int(B, "B");
    const int hidden = checked_int(Hkv * D, "Hkv * D");
    const int cap = checked_int(capacity, "capacity");

    cudaStream_t stream = get_cuda_context().stream();
    dispatch_float(k.dtype(), [&]<typename T>() {
        append_decode_kv_kernel<T><<<static_cast<unsigned>(batch), kBlockSize, 0, stream>>>(
            k.data<T>(), v.data<T>(), cache.key.data<T>(), cache.value.data<T>(),
            position_ids.data<int32_t>(), hidden, cap);
    });
    check_cuda(cudaGetLastError(), "append_decode_kv_cache launch");
}

void increment_position_ids_(Tensor& position_ids) {
    require_cuda_contiguous(position_ids, "position_ids");
    if (position_ids.dtype() != DType::INT32) {
        throw std::invalid_argument("position_ids must be INT32");
    }
    if (position_ids.numel() == 0) {
        return;
    }
    if (position_ids.numel() > static_cast<int64_t>(INT32_MAX)) {
        throw std::invalid_argument("position_ids is too large");
    }

    const int n = static_cast<int>(position_ids.numel());
    const int blocks = (n + kBlockSize - 1) / kBlockSize;
    increment_int32_kernel<<<static_cast<unsigned>(blocks), kBlockSize, 0,
                             get_cuda_context().stream()>>>(position_ids.data<int32_t>(), n);
    check_cuda(cudaGetLastError(), "increment_position_ids launch");
}

}  // namespace llm
