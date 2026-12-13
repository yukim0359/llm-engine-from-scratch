#include "llm/model/model_loader.hpp"

#include <string>
#include <utility>
#include <vector>

#include "llm/model/config_loader.hpp"
#include "llm/model/safetensors.hpp"

namespace llm {

Model load_model(const std::filesystem::path& dir, std::optional<DType> dtype) {
    const CheckpointConfig checkpoint = load_config(dir / "config.json");
    const ModelConfig& config = checkpoint.model;

    SafetensorsFile file(dir / "model.safetensors");

    const auto load = [&](const std::string& name) {
        Tensor t = file.load(name);
        return dtype ? t.to(*dtype) : t;
    };

    Tensor embed = load("model.embed_tokens.weight");

    std::vector<TransformerBlockWeights> layers;
    layers.reserve(static_cast<size_t>(config.num_hidden_layers));

    for (int64_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";

        TransformerBlockWeights w;
        w.input_layernorm = load(p + "input_layernorm.weight");
        w.attention.q_proj = load(p + "self_attn.q_proj.weight");
        w.attention.k_proj = load(p + "self_attn.k_proj.weight");
        w.attention.v_proj = load(p + "self_attn.v_proj.weight");
        w.attention.o_proj = load(p + "self_attn.o_proj.weight");
        w.post_attention_layernorm = load(p + "post_attention_layernorm.weight");
        w.mlp.gate_proj = load(p + "mlp.gate_proj.weight");
        w.mlp.up_proj = load(p + "mlp.up_proj.weight");
        w.mlp.down_proj = load(p + "mlp.down_proj.weight");
        layers.push_back(std::move(w));
    }

    Tensor norm = load("model.norm.weight");
    Tensor lm_head = checkpoint.tie_word_embeddings ? embed : load("lm_head.weight");

    return Model(config, std::move(embed), std::move(layers), std::move(norm), std::move(lm_head));
}

}  // namespace llm
