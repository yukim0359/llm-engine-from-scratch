#include <stdexcept>
#include <utility>
#include <vector>

#include "llm/core/profiler.hpp"
#include "llm/model/model.hpp"
#include "llm/model/model_checks.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

Model::Model(ModelConfig config, Tensor embed_tokens, std::vector<TransformerBlockWeights> layers,
             Tensor norm, LinearWeight lm_head)
    : config_(std::move(config)),
      embed_tokens_(std::move(embed_tokens)),
      layers_(std::move(layers)),
      norm_(std::move(norm)),
      lm_head_(std::move(lm_head)) {
    validate_config(config_);

    if (static_cast<int64_t>(layers_.size()) != config_.num_hidden_layers) {
        throw std::invalid_argument("layers size must match num_hidden_layers");
    }

    const DType dtype = embed_tokens_.dtype();
    const int64_t V = config_.vocab_size;
    const int64_t C = config_.hidden_size;

    require_weight(embed_tokens_, "embed_tokens", {V, C}, dtype);
    require_weight(norm_, "norm", {C}, dtype);
    require_linear_weight(lm_head_, "lm_head", V, C, dtype);

    for (const auto& layer : layers_) {
        validate_block_weights(layer, config_, dtype);
    }
}

KVCache Model::make_kv_cache(int64_t capacity, int64_t batch_size) const {
    if (capacity <= 0 || capacity > config_.max_position_embeddings) {
        throw std::invalid_argument("invalid KV cache capacity");
    }
    if (batch_size <= 0) {
        throw std::invalid_argument("invalid KV cache batch size");
    }
    return KVCache(config_, embed_tokens_.dtype(), capacity, batch_size);
}

void Model::validate_kv_cache(const KVCache& cache) const {
    if (static_cast<int64_t>(cache.layers_.size()) != config_.num_hidden_layers) {
        throw std::invalid_argument("KV cache layer count mismatch");
    }
    if (cache.capacity_ <= 0 || cache.capacity_ > config_.max_position_embeddings) {
        throw std::invalid_argument("invalid KV cache capacity");
    }

    const DType dtype = embed_tokens_.dtype();
    const std::vector<int64_t> shape = {
        cache.batch_size_,
        cache.capacity_,
        config_.num_key_value_heads,
        config_.head_dim,
    };

    for (const auto& layer : cache.layers_) {
        if (layer.key.dtype() != dtype || layer.value.dtype() != dtype) {
            throw std::invalid_argument("KV cache dtype mismatch");
        }
        if (layer.key.shape() != shape || layer.value.shape() != shape) {
            throw std::invalid_argument("KV cache shape mismatch");
        }
        if (layer.key.device() != Device::Cuda || layer.value.device() != Device::Cuda) {
            throw std::invalid_argument("KV cache must be on CUDA");
        }
    }
}

Tensor Model::compute_logits(const Tensor& x) const {
    Tensor h;
    {
        LLM_PROFILE_SCOPE("final_rmsnorm");
        h = rmsnorm(x, norm_, config_.rms_norm_eps);
    }
    {
        LLM_PROFILE_SCOPE("lm_head");
        return linear(h, lm_head_);
    }
}

Tensor Model::forward(const Tensor& input_ids, const Tensor& position_ids, KVCache* cache,
                      bool last_token_only) const {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous(input_ids, "input_ids");
    require_cuda_contiguous(position_ids, "position_ids");

    if (input_ids.dtype() != DType::INT32 || position_ids.dtype() != DType::INT32) {
        throw std::invalid_argument("input_ids and position_ids must be INT32");
    }
    if (input_ids.shape().size() != 2 || position_ids.shape().size() != 2) {
        throw std::invalid_argument("forward expects input_ids/position_ids[B,S]");
    }
    if (input_ids.shape() != position_ids.shape()) {
        throw std::invalid_argument("input_ids and position_ids shapes must match");
    }

    const int64_t S = input_ids.size(1);
    const int64_t past_len = cache ? cache->length_ : 0;

    if (last_token_only && S == 0) {
        throw std::invalid_argument("empty sequence");
    }

    if (cache) {
        if (input_ids.size(0) != cache->batch_size_ || S <= 0) {
            throw std::invalid_argument("KV cache batch mismatch");
        }
        if (S > cache->capacity_ - past_len) {
            throw std::invalid_argument("KV cache overflow");
        }
        validate_kv_cache(*cache);
    }

    auto x = embedding(input_ids, embed_tokens_);
    for (size_t i = 0; i < layers_.size(); ++i) {
        auto* layer_cache = cache ? &cache->layers_[i] : nullptr;
        x = transformer_block(x, position_ids, layers_[i], config_, layer_cache, past_len);
    }

    if (last_token_only) {
        x = x.narrow(1, x.size(1) - 1, 1).contiguous();
    }

    Tensor logits = compute_logits(x);

    if (cache) {
        cache->advance(S);
    }

    return logits;
}

Tensor Model::decode(const Tensor& input_ids, const Tensor& position_ids, KVCache& cache) const {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous(input_ids, "input_ids");
    require_cuda_contiguous(position_ids, "position_ids");

    if (input_ids.dtype() != DType::INT32 || position_ids.dtype() != DType::INT32) {
        throw std::invalid_argument("input_ids and position_ids must be INT32");
    }
    if (input_ids.shape().size() != 2 || position_ids.shape() != input_ids.shape()) {
        throw std::invalid_argument("decode expects input_ids/position_ids[B,1]");
    }
    if (input_ids.size(1) != 1 || input_ids.size(0) != cache.batch_size_) {
        throw std::invalid_argument("decode batch or query length mismatch");
    }

    validate_kv_cache(cache);

    auto x = embedding(input_ids, embed_tokens_);
    for (size_t i = 0; i < layers_.size(); ++i) {
        x = transformer_block(x, position_ids, layers_[i], config_, &cache.layers_[i],
                              /*past_len=*/0, /*gpu_kv_length=*/true);
    }

    return compute_logits(x);
}

}  // namespace llm
