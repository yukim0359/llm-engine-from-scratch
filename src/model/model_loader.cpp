#include "llm/model/model_loader.hpp"

#include <string>
#include <utility>
#include <vector>

#include "llm/model/config_loader.hpp"
#include "llm/model/model_checks.hpp"
#include "llm/model/safetensors.hpp"
#include "llm/model/weight_utils.hpp"

namespace llm {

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

    const int64_t C = config.hidden_size;
    const int64_t I = config.intermediate_size;
    const int64_t Q = config.num_attention_heads * config.head_dim;
    const int64_t KV = config.num_key_value_heads * config.head_dim;

    std::vector<TransformerBlockWeights> layers;
    layers.reserve(static_cast<size_t>(config.num_hidden_layers));

    for (int64_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";

        TransformerBlockWeights w;
        w.input_layernorm = load(p + "input_layernorm.weight");

        Tensor q = load(p + "self_attn.q_proj.weight");
        Tensor k = load(p + "self_attn.k_proj.weight");
        Tensor v = load(p + "self_attn.v_proj.weight");
        require_weight(q, "q_proj", {Q, C}, weight_dtype);
        require_weight(k, "k_proj", {KV, C}, weight_dtype);
        require_weight(v, "v_proj", {KV, C}, weight_dtype);
        w.attention.qkv_proj = concat_rows({q, k, v});
        if (config.qk_norm) {
            w.attention.qk_norm = QKNormWeights{
                load(p + "self_attn.q_norm.weight"),
                load(p + "self_attn.k_norm.weight"),
            };
        }

        w.attention.o_proj = load(p + "self_attn.o_proj.weight");
        w.post_attention_layernorm = load(p + "post_attention_layernorm.weight");

        Tensor gate = load(p + "mlp.gate_proj.weight");
        Tensor up = load(p + "mlp.up_proj.weight");
        require_weight(gate, "gate_proj", {I, C}, weight_dtype);
        require_weight(up, "up_proj", {I, C}, weight_dtype);
        w.mlp.gate_up_proj = concat_rows({gate, up});
        w.mlp.down_proj = load(p + "mlp.down_proj.weight");
        layers.push_back(std::move(w));
    }

    Tensor norm = load("model.norm.weight");
    Tensor lm_head = checkpoint.tie_word_embeddings ? embed : load("lm_head.weight");

    return Model(config, std::move(embed), std::move(layers), std::move(norm), std::move(lm_head));
}

}  // namespace llm
