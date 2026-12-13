#include <stdexcept>
#include <utility>

#include "llm/core/profiler.hpp"
#include "llm/model/model.hpp"
#include "llm/model/model_checks.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

Model::Model(ModelConfig config, Tensor embed_tokens, std::vector<TransformerBlockWeights> layers,
             Tensor norm, Tensor lm_head)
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
    require_weight(lm_head_, "lm_head", {V, C}, dtype);

    for (const auto& layer : layers_) {
        validate_block_weights(layer, config_, dtype);
    }
}

Tensor Model::forward(const Tensor& input_ids, const Tensor& position_ids) const {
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

    auto x = embedding(input_ids, embed_tokens_);
    for (const auto& layer : layers_) {
        x = transformer_block(x, position_ids, layer, config_);
    }
    {
        LLM_PROFILE_SCOPE("final_rmsnorm");
        x = rmsnorm(x, norm_, config_.rms_norm_eps);
    }
    {
        LLM_PROFILE_SCOPE("lm_head");
        return linear(x, lm_head_);
    }
}

}  // namespace llm
