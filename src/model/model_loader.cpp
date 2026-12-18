#include "llm/model/model_loader.hpp"

#include <string>
#include <utility>
#include <vector>

#include "llm/model/config_loader.hpp"
#include "llm/model/model_checks.hpp"
#include "llm/model/safetensors.hpp"
#include "llm/model/weight_utils.hpp"

namespace llm {

namespace {

template <typename Loader>
AttentionWeights load_attention_weights(const Loader& load, const std::string& prefix,
                                        const ModelConfig& config, DType dtype) {
    const int64_t C = config.hidden_size;
    const int64_t Q = config.num_attention_heads * config.head_dim;
    const int64_t KV = config.num_key_value_heads * config.head_dim;

    Tensor q = load(prefix + "q_proj.weight");
    Tensor k = load(prefix + "k_proj.weight");
    Tensor v = load(prefix + "v_proj.weight");
    require_weight(q, "q_proj", {Q, C}, dtype);
    require_weight(k, "k_proj", {KV, C}, dtype);
    require_weight(v, "v_proj", {KV, C}, dtype);

    AttentionWeights w;
    w.qkv_proj = concat_rows({q, k, v});
    w.o_proj = load(prefix + "o_proj.weight");
    if (config.qk_norm) {
        w.qk_norm = QKNormWeights{
            load(prefix + "q_norm.weight"),
            load(prefix + "k_norm.weight"),
        };
    }
    return w;
}

template <typename Loader>
MLPWeights load_mlp_weights(const Loader& load, const std::string& prefix,
                            const ModelConfig& config, DType dtype) {
    const int64_t C = config.hidden_size;
    const int64_t I = config.intermediate_size;

    Tensor gate = load(prefix + "gate_proj.weight");
    Tensor up = load(prefix + "up_proj.weight");
    require_weight(gate, "gate_proj", {I, C}, dtype);
    require_weight(up, "up_proj", {I, C}, dtype);

    MLPWeights w;
    w.gate_up_proj = concat_rows({gate, up});
    w.down_proj = load(prefix + "down_proj.weight");
    return w;
}

template <typename Loader>
MoEWeights load_moe_weights(const Loader& load, const std::string& prefix,
                            const ModelConfig& config, DType dtype) {
    const int64_t E = config.moe->num_experts;
    const int64_t C = config.hidden_size;
    const int64_t I = config.moe->intermediate_size;

    MoEWeights w;
    w.router = load(prefix + "gate.weight");
    require_weight(w.router, "router", {E, C}, dtype);

    w.gate_up_proj = Tensor({E, 2 * I, C}, dtype, Device::Cuda);
    w.down_proj = Tensor({E, C, I}, dtype, Device::Cuda);

    for (int64_t e = 0; e < E; ++e) {
        const std::string p = prefix + "experts." + std::to_string(e) + ".";

        Tensor gate = load(p + "gate_proj.weight");
        Tensor up = load(p + "up_proj.weight");
        Tensor down = load(p + "down_proj.weight");

        require_weight(gate, "gate_proj", {I, C}, dtype);
        require_weight(up, "up_proj", {I, C}, dtype);
        require_weight(down, "down_proj", {C, I}, dtype);

        Tensor gate_up = w.gate_up_proj.narrow(0, e, 1).view({2 * I, C});
        gate_up.narrow(0, 0, I).copy_(gate);
        gate_up.narrow(0, I, I).copy_(up);
        w.down_proj.narrow(0, e, 1).view({C, I}).copy_(down);
    }

    return w;
}

}  // namespace

Model load_model(const std::filesystem::path& dir, std::optional<DType> dtype) {
    CheckpointConfig checkpoint = load_config(dir / "config.json");
    apply_generation_config(checkpoint.model, dir / "generation_config.json");
    const ModelConfig& config = checkpoint.model;

    SafetensorsCheckpoint file(dir);

    const auto load = [&](const std::string& name) {
        Tensor t = file.load(name);
        return dtype ? t.to(*dtype) : t;
    };

    Tensor embed = load("model.embed_tokens.weight");
    const DType weight_dtype = embed.dtype();

    std::vector<TransformerBlockWeights> layers;
    layers.reserve(static_cast<size_t>(config.num_hidden_layers));

    for (int64_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";

        TransformerBlockWeights w;
        w.input_layernorm = load(p + "input_layernorm.weight");
        w.attention = load_attention_weights(load, p + "self_attn.", config, weight_dtype);
        w.post_attention_layernorm = load(p + "post_attention_layernorm.weight");
        if (config.moe) {
            w.mlp = load_moe_weights(load, p + "mlp.", config, weight_dtype);
        } else {
            w.mlp = load_mlp_weights(load, p + "mlp.", config, weight_dtype);
        }
        layers.push_back(std::move(w));
    }

    Tensor norm = load("model.norm.weight");
    Tensor lm_head = checkpoint.tie_word_embeddings ? embed : load("lm_head.weight");

    return Model(config, std::move(embed), std::move(layers), std::move(norm), std::move(lm_head));
}

}  // namespace llm
