#pragma once

#include <cstdint>
#include <utility>
#include <variant>
#include <vector>

#include "llm/model/model.hpp"
#include "llm/model/weight_utils.hpp"
#include "test_utils.hpp"

inline ModelConfig tiny_config(int64_t layers = 1) {
    ModelConfig c;
    c.vocab_size = 32;
    c.hidden_size = 16;
    c.intermediate_size = 32;
    c.num_hidden_layers = layers;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 2;
    c.head_dim = 4;
    c.rms_norm_eps = 1e-5f;
    c.rope_theta = 10000.f;
    c.bos_token_id = 1;
    c.eos_token_ids = {2};
    c.max_position_embeddings = 32;
    return c;
}

template <typename T>
Tensor rand_weight(std::vector<int64_t> shape, uint32_t seed) {
    size_t n = 1;
    for (int64_t d : shape) {
        n *= static_cast<size_t>(d);
    }
    return Tensor::from_host(std::move(shape), random_vector<T>(n, seed), Device::Cuda);
}

template <typename T>
TransformerBlockWeights make_block_weights(const ModelConfig& c, uint32_t seed) {
    const int64_t C = c.hidden_size;
    const int64_t I = c.intermediate_size;
    const int64_t Hq = c.num_attention_heads;
    const int64_t Hkv = c.num_key_value_heads;
    const int64_t D = c.head_dim;

    TransformerBlockWeights w;
    w.input_layernorm = rand_weight<T>({C}, seed++);
    auto q = rand_weight<T>({Hq * D, C}, seed++);
    auto k = rand_weight<T>({Hkv * D, C}, seed++);
    auto v = rand_weight<T>({Hkv * D, C}, seed++);
    w.attention.qkv_proj = concat_rows({q, k, v});
    if (c.qk_norm) {
        w.attention.qk_norm = QKNormWeights{
            rand_weight<T>({D}, seed++),
            rand_weight<T>({D}, seed++),
        };
    }
    w.attention.o_proj = rand_weight<T>({C, Hq * D}, seed++);
    w.post_attention_layernorm = rand_weight<T>({C}, seed++);
    if (c.moe) {
        const int64_t E = c.moe->num_experts;
        const int64_t expert_i = c.moe->intermediate_size;
        MoEWeights moe;
        moe.router = rand_weight<T>({E, C}, seed++);
        moe.gate_up_proj = rand_weight<T>({E, 2 * expert_i, C}, seed++);
        moe.down_proj = rand_weight<T>({E, C, expert_i}, seed++);
        w.mlp = std::move(moe);
    } else {
        MLPWeights mlp;
        auto gate = rand_weight<T>({I, C}, seed++);
        auto up = rand_weight<T>({I, C}, seed++);
        mlp.gate_up_proj = concat_rows({gate, up});
        mlp.down_proj = rand_weight<T>({C, I}, seed++);
        w.mlp = std::move(mlp);
    }
    return w;
}

struct ModelWeights {
    Tensor embed_tokens;
    std::vector<TransformerBlockWeights> layers;
    Tensor norm;
    Tensor lm_head;
};

template <typename T>
ModelWeights make_model_weights(const ModelConfig& c, uint32_t seed = 0,
                                bool tie_word_embeddings = false) {
    const int64_t V = c.vocab_size;
    const int64_t C = c.hidden_size;

    ModelWeights w;
    w.embed_tokens = rand_weight<T>({V, C}, seed++);
    w.layers.reserve(static_cast<size_t>(c.num_hidden_layers));
    for (int64_t i = 0; i < c.num_hidden_layers; ++i) {
        w.layers.push_back(make_block_weights<T>(c, seed + 100u * static_cast<uint32_t>(i)));
    }
    w.norm = rand_weight<T>({C}, seed + 1000);
    w.lm_head = tie_word_embeddings ? w.embed_tokens : rand_weight<T>({V, C}, seed + 1001);
    return w;
}

template <typename T>
Model make_model(const ModelConfig& c, uint32_t seed = 0, bool tie_word_embeddings = false) {
    ModelWeights w = make_model_weights<T>(c, seed, tie_word_embeddings);
    return Model(c, std::move(w.embed_tokens), std::move(w.layers), std::move(w.norm),
                 std::move(w.lm_head));
}
