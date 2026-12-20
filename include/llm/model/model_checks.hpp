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
    if (config.intermediate_size > std::numeric_limits<int64_t>::max() / 2) {
        throw std::invalid_argument("mlp projection rows overflow");
    }
    if (config.num_attention_heads <= 0 || config.num_key_value_heads <= 0 ||
        config.head_dim <= 0) {
        throw std::invalid_argument("model config head dims must be positive");
    }
    if (config.num_attention_heads % config.num_key_value_heads != 0) {
        throw std::invalid_argument("num_attention_heads must be divisible by num_key_value_heads");
    }
    // Reject products that do not fit in int64.
    if (config.num_attention_heads > std::numeric_limits<int64_t>::max() / config.head_dim ||
        config.num_key_value_heads > std::numeric_limits<int64_t>::max() / config.head_dim) {
        throw std::invalid_argument("attention head dimension product overflows");
    }
    const int64_t q_dim = config.num_attention_heads * config.head_dim;
    const int64_t kv_dim = config.num_key_value_heads * config.head_dim;
    if (kv_dim > (std::numeric_limits<int64_t>::max() - q_dim) / 2) {
        throw std::invalid_argument("qkv projection rows overflow");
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
    if (config.moe) {
        const MoEConfig& moe = *config.moe;
        if (moe.num_experts <= 0 || moe.intermediate_size <= 0) {
            throw std::invalid_argument("moe sizes must be positive");
        }
        if (moe.intermediate_size > std::numeric_limits<int64_t>::max() / 2) {
            throw std::invalid_argument("moe projection rows overflow");
        }
        if (moe.num_experts_per_tok <= 0 || moe.num_experts_per_tok > moe.num_experts) {
            throw std::invalid_argument("num_experts_per_tok must be in (0, num_experts]");
        }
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

inline void require_linear_weight(const LinearWeight& weight, const char* name, int64_t N,
                                  int64_t C, DType activation_dtype) {
    if (const auto* dense = std::get_if<Tensor>(&weight)) {
        require_weight(*dense, name, {N, C}, activation_dtype);
        return;
    }

    const auto& quantized = std::get<Int4Weight>(weight);
    require_int4_weight(quantized, name);
    if (N <= 0 || C <= 0 || C % quantized.group_size != 0 ||
        quantized.packed.shape() != std::vector<int64_t>{N, C / kInt4ValuesPerWord}) {
        throw std::invalid_argument(std::string(name) + " shape mismatch");
    }
}

inline void validate_block_weights(const TransformerBlockWeights& w, const ModelConfig& config,
                                   DType dtype) {
    const int64_t C = config.hidden_size;
    const int64_t I = config.intermediate_size;
    const int64_t Q = config.num_attention_heads * config.head_dim;
    const int64_t KV = config.num_key_value_heads * config.head_dim;

    require_weight(w.input_layernorm, "input_layernorm", {C}, dtype);
    require_linear_weight(w.attention.qkv_proj, "qkv_proj", Q + 2 * KV, C, dtype);
    require_linear_weight(w.attention.o_proj, "o_proj", C, Q, dtype);
    if (config.qk_norm) {
        if (!w.attention.qk_norm) {
            throw std::invalid_argument("qk_norm weights are required");
        }
        require_weight(w.attention.qk_norm->q, "q_norm", {config.head_dim}, dtype);
        require_weight(w.attention.qk_norm->k, "k_norm", {config.head_dim}, dtype);
    } else if (w.attention.qk_norm) {
        throw std::invalid_argument("qk_norm weights require qk_norm");
    }
    require_weight(w.post_attention_layernorm, "post_attention_layernorm", {C}, dtype);
    if (config.moe) {
        const auto* moe = std::get_if<MoEWeights>(&w.mlp);
        if (moe == nullptr) {
            throw std::invalid_argument("moe weights are required");
        }
        const int64_t E = config.moe->num_experts;
        const int64_t expert_i = config.moe->intermediate_size;
        require_weight(moe->router, "router", {E, C}, dtype);
        require_weight(moe->gate_up_proj, "gate_up_proj", {E, 2 * expert_i, C}, dtype);
        require_weight(moe->down_proj, "down_proj", {E, C, expert_i}, dtype);
    } else if (const auto* mlp = std::get_if<MLPWeights>(&w.mlp)) {
        require_linear_weight(mlp->gate_up_proj, "gate_up_proj", 2 * I, C, dtype);
        require_linear_weight(mlp->down_proj, "down_proj", C, I, dtype);
    } else {
        throw std::invalid_argument("dense mlp weights are required");
    }
}

}  // namespace llm
