#include "model_loader.hpp"

#include <string>
#include <utility>
#include <vector>

#include "config_loader.hpp"
#include "safetensors.hpp"

Model load_model(const std::filesystem::path& dir) {
    const CheckpointConfig checkpoint = load_config(dir / "config.json");
    const ModelConfig& config = checkpoint.model;

    SafetensorsFile file(dir / "model.safetensors");

    Tensor embed = file.load("model.embed_tokens.weight");

    std::vector<TransformerBlockWeights> layers;
    layers.reserve(static_cast<size_t>(config.num_hidden_layers));

    for (int64_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";

        TransformerBlockWeights w;
        w.input_layernorm = file.load(p + "input_layernorm.weight");
        w.q_proj = file.load(p + "self_attn.q_proj.weight");
        w.k_proj = file.load(p + "self_attn.k_proj.weight");
        w.v_proj = file.load(p + "self_attn.v_proj.weight");
        w.o_proj = file.load(p + "self_attn.o_proj.weight");
        w.post_attention_layernorm = file.load(p + "post_attention_layernorm.weight");
        w.gate_proj = file.load(p + "mlp.gate_proj.weight");
        w.up_proj = file.load(p + "mlp.up_proj.weight");
        w.down_proj = file.load(p + "mlp.down_proj.weight");
        layers.push_back(std::move(w));
    }

    Tensor norm = file.load("model.norm.weight");
    Tensor lm_head = checkpoint.tie_word_embeddings ? embed : file.load("lm_head.weight");

    return Model(config, std::move(embed), std::move(layers), std::move(norm), std::move(lm_head));
}
