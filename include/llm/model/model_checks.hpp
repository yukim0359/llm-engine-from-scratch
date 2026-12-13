#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "llm/model/model.hpp"
#include "llm/ops/op_checks.hpp"

namespace llm {

inline void validate_config(const ModelConfig& config) {
    if (config.num_hidden_layers < 0) {
        throw std::invalid_argument("num_hidden_layers must be non-negative");
    }
    if (config.hidden_size <= 0 || config.intermediate_size <= 0 || config.vocab_size <= 0) {
        throw std::invalid_argument("model config sizes must be positive");
    }
    if (config.num_attention_heads <= 0 || config.num_key_value_heads <= 0 ||
        config.head_dim <= 0) {
        throw std::invalid_argument("model config head dims must be positive");
    }
    if (config.num_attention_heads % config.num_key_value_heads != 0) {
        throw std::invalid_argument("num_attention_heads must be divisible by num_key_value_heads");
    }
    // Avoid signed overflow from Hq * D on huge configs.
    if (config.hidden_size % config.num_attention_heads != 0 ||
        config.hidden_size / config.num_attention_heads != config.head_dim) {
        throw std::invalid_argument("hidden_size must equal num_attention_heads * head_dim");
    }
    if (config.head_dim % 2 != 0) {
        throw std::invalid_argument("head_dim must be even for RoPE");
    }
    if (!std::isfinite(config.rms_norm_eps) || config.rms_norm_eps <= 0.f) {
        throw std::invalid_argument("rms_norm_eps must be finite and positive");
    }
    if (!std::isfinite(config.rope_theta) || config.rope_theta <= 0.f) {
        throw std::invalid_argument("rope_theta must be finite and positive");
    }
    if (config.max_position_embeddings <= 0 ||
        config.max_position_embeddings > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("max_position_embeddings must fit in INT32 and be positive");
    }
}

inline void require_weight(const Tensor& t, const char* name, const std::vector<int64_t>& shape,
                           DType dtype) {
    require_cuda_contiguous_floating(t, name);
    if (t.dtype() != dtype) {
        throw std::invalid_argument(std::string(name) + " dtype mismatch");
    }
    if (t.shape() != shape) {
        throw std::invalid_argument(std::string(name) + " shape mismatch");
    }
}

inline void validate_block_weights(const TransformerBlockWeights& w, const ModelConfig& config,
                                   DType dtype) {
    const int64_t C = config.hidden_size;
    const int64_t I = config.intermediate_size;
    const int64_t G = config.num_attention_heads / config.num_key_value_heads;
    // After validate_config: C == Hq * D, so q/o are C and kv is C / G.
    const int64_t kv_dim = C / G;

    require_weight(w.input_layernorm, "input_layernorm", {C}, dtype);
    require_weight(w.attention.q_proj, "q_proj", {C, C}, dtype);
    require_weight(w.attention.k_proj, "k_proj", {kv_dim, C}, dtype);
    require_weight(w.attention.v_proj, "v_proj", {kv_dim, C}, dtype);
    require_weight(w.attention.o_proj, "o_proj", {C, C}, dtype);
    require_weight(w.post_attention_layernorm, "post_attention_layernorm", {C}, dtype);
    require_weight(w.mlp.gate_proj, "gate_proj", {I, C}, dtype);
    require_weight(w.mlp.up_proj, "up_proj", {I, C}, dtype);
    require_weight(w.mlp.down_proj, "down_proj", {C, I}, dtype);
}

}  // namespace llm
