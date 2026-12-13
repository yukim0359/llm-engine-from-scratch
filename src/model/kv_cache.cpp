#include "llm/model/kv_cache.hpp"

#include <vector>

#include "llm/model/model.hpp"
#include "llm/model/model_checks.hpp"

namespace llm {

KVCache::KVCache(const ModelConfig& config, DType dtype) {
    validate_config(config);

    capacity_ = config.max_position_embeddings;

    const std::vector<int64_t> shape = {
        1,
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
