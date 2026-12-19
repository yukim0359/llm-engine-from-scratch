#include "llm/model/kv_cache.hpp"

#include <stdexcept>
#include <vector>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/types.hpp"
#include "llm/model/model.hpp"
#include "llm/model/model_checks.hpp"

namespace llm {

namespace {

void copy_batch_rows(Tensor& dst_cache, const Tensor& src, int64_t past_len) {
    const int64_t B = src.size(0);
    const int64_t S = src.size(1);
    const int64_t Hkv = src.size(2);
    const int64_t D = src.size(3);

    Tensor dst = dst_cache.narrow(1, past_len, S);
    const size_t elem = dtype_nbytes(src.dtype());
    const size_t row_bytes = static_cast<size_t>(Hkv) * static_cast<size_t>(D) * elem;
    const size_t width = static_cast<size_t>(S) * row_bytes;
    const size_t src_pitch = src.stride(0) * elem;
    const size_t dst_pitch = dst_cache.stride(0) * elem;

    if (src_pitch < width || dst_pitch < width) {
        throw std::invalid_argument("append_kv_cache pitch is smaller than the copied row");
    }

    check_cuda(cudaMemcpy2DAsync(dst.data(), dst_pitch, src.data(), src_pitch, width,
                                 static_cast<size_t>(B), cudaMemcpyDeviceToDevice,
                                 get_cuda_context().stream()),
               "append kv cache");
}

}  // namespace

void append_kv_cache(LayerKVCache& cache, const Tensor& k, const Tensor& v, int64_t past_len) {
    if (k.shape().size() != 4 || v.shape() != k.shape()) {
        throw std::invalid_argument("append_kv_cache expects k/v[B,S,Hkv,D]");
    }
    if (k.dtype() != v.dtype() || k.device() != Device::Cuda || v.device() != Device::Cuda) {
        throw std::invalid_argument("append_kv_cache requires matching CUDA k and v");
    }
    if (!k.is_contiguous() || !v.is_contiguous()) {
        throw std::invalid_argument("append_kv_cache requires contiguous k and v");
    }
    if (cache.key.shape().size() != 4 || cache.value.shape() != cache.key.shape() ||
        cache.key.dtype() != k.dtype() || cache.value.dtype() != k.dtype()) {
        throw std::invalid_argument("append_kv_cache cache mismatch");
    }

    const int64_t B = k.size(0);
    const int64_t S = k.size(1);
    const int64_t Hkv = k.size(2);
    const int64_t D = k.size(3);
    const int64_t capacity = cache.key.size(1);
    if (cache.key.size(0) != B || cache.key.size(2) != Hkv || cache.key.size(3) != D ||
        cache.value.size(0) != B || cache.value.size(1) != capacity) {
        throw std::invalid_argument("append_kv_cache shape mismatch");
    }
    if (past_len < 0 || S < 0 || past_len > capacity || S > capacity - past_len) {
        throw std::invalid_argument("append_kv_cache overflow");
    }
    if (B == 0 || S == 0) {
        return;
    }

    copy_batch_rows(cache.key, k, past_len);
    copy_batch_rows(cache.value, v, past_len);
}

void KVCache::advance(int64_t count) {
    if (count < 0 || count > capacity_ - length_) {
        throw std::invalid_argument("KV cache overflow");
    }
    length_ += count;
}

KVCache::KVCache(const ModelConfig& config, DType dtype, int64_t capacity, int64_t batch_size) {
    validate_config(config);

    if (capacity <= 0 || capacity > config.max_position_embeddings) {
        throw std::invalid_argument("invalid KV cache capacity");
    }
    if (batch_size <= 0) {
        throw std::invalid_argument("invalid KV cache batch size");
    }

    batch_size_ = batch_size;
    capacity_ = capacity;

    const std::vector<int64_t> shape = {
        batch_size_,
        capacity_,
        config.num_key_value_heads,
        config.head_dim,
    };

    layers_.reserve(static_cast<size_t>(config.num_hidden_layers));

    for (int64_t i = 0; i < config.num_hidden_layers; ++i) {
        layers_.push_back({
            Tensor(shape, dtype, Device::Cuda),
            Tensor(shape, dtype, Device::Cuda),
        });
    }
}

}  // namespace llm
