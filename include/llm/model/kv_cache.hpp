#pragma once

#include <cstdint>
#include <vector>

#include "llm/core/tensor.hpp"

namespace llm {

struct ModelConfig;
class Model;

struct LayerKVCache {
    Tensor key;
    Tensor value;
};

// Copy contiguous k/v[B,S,Hkv,D] into cache[:, past_len, :, :].
// Cache may be wider than S along the sequence axis. One 2D copy per tensor.
void append_kv_cache(LayerKVCache& cache, const Tensor& k, const Tensor& v, int64_t past_len);

// Write k/v[B,1,Hkv,D] at cache[:, position_ids[b], :, :]. The position lives on device
// so a captured graph can replay this kernel as the position changes.
void append_decode_kv_cache(LayerKVCache& cache, const Tensor& k, const Tensor& v,
                            const Tensor& position_ids);

// position_ids += 1. Used at the end of a captured decode step.
void increment_position_ids_(Tensor& position_ids);

class KVCache {
public:
    KVCache(const ModelConfig& config, DType dtype, int64_t capacity, int64_t batch_size = 1);

    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;
    KVCache(KVCache&&) noexcept = default;
    KVCache& operator=(KVCache&&) noexcept = default;

    int64_t batch_size() const noexcept { return batch_size_; }
    int64_t length() const noexcept { return length_; }
    int64_t capacity() const noexcept { return capacity_; }

    void reset() noexcept { length_ = 0; }

    // Host bookkeeping for tokens already written. Decode graphs do not call this
    // during capture; the generation loop advances it after each replay.
    void advance(int64_t count);

private:
    friend class Model;

    std::vector<LayerKVCache> layers_;
    int64_t batch_size_ = 1;
    int64_t length_ = 0;
    int64_t capacity_ = 0;
};

}  // namespace llm
