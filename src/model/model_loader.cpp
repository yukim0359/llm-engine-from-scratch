#include "llm/model/model_loader.hpp"

#include <string>
#include <utility>
#include <vector>

#include "llm/model/config_loader.hpp"
#include "llm/model/model_checks.hpp"
#include "llm/model/safetensors.hpp"
#include "llm/model/weight_utils.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

LinearWeight load_linear_weight(const SafetensorsCheckpoint& file, const std::string& prefix,
                                const std::optional<GPTQConfig>& gptq, DType dtype) {
    const bool has_dense = file.contains(prefix + ".weight");
    const bool has_qweight = file.contains(prefix + ".qweight");
    const bool has_qzeros = file.contains(prefix + ".qzeros");
    const bool has_scales = file.contains(prefix + ".scales");
    const bool has_g_idx = file.contains(prefix + ".g_idx");
    const bool any_quantized = has_qweight || has_qzeros || has_scales || has_g_idx;

    if (has_dense && any_quantized) {
        throw std::invalid_argument("ambiguous linear weight: " + prefix);
    }
    if (any_quantized) {
        if (!gptq) {
            throw std::invalid_argument("GPTQ config is required");
        }
        if (!has_qweight || !has_qzeros || !has_scales || !has_g_idx) {
            throw std::invalid_argument("incomplete GPTQ weight: " + prefix);
        }
        return repack_gptq(file.load(prefix + ".qweight"), file.load(prefix + ".qzeros"),
                           file.load(prefix + ".scales"), file.load(prefix + ".g_idx"),
                           gptq->group_size, gptq->format);
    }
    if (has_dense) {
        Tensor weight = file.load(prefix + ".weight");
        require_floating(weight, "weight");
        return weight.to(dtype);
    }
    throw std::invalid_argument("missing linear weight: " + prefix);
}

template <typename DenseLoader, typename LinearLoader>
AttentionWeights load_attention_weights(const DenseLoader& load_dense,
                                        const LinearLoader& load_linear, const std::string& prefix,
                                        const ModelConfig& config, DType dtype) {
    const int64_t C = config.hidden_size;
    const int64_t Q = config.num_attention_heads * config.head_dim;
    const int64_t KV = config.num_key_value_heads * config.head_dim;

    LinearWeight q = load_linear(prefix + "q_proj");
    LinearWeight k = load_linear(prefix + "k_proj");
    LinearWeight v = load_linear(prefix + "v_proj");
    require_linear_weight(q, "q_proj", Q, C, dtype);
    require_linear_weight(k, "k_proj", KV, C, dtype);
    require_linear_weight(v, "v_proj", KV, C, dtype);

    AttentionWeights w;
    w.qkv_proj = concat_linear_rows({q, k, v});
    w.o_proj = load_linear(prefix + "o_proj");
    if (config.qk_norm) {
        w.qk_norm = QKNormWeights{
            load_dense(prefix + "q_norm.weight"),
            load_dense(prefix + "k_norm.weight"),
        };
    }
    return w;
}

template <typename LinearLoader>
MLPWeights load_mlp_weights(const LinearLoader& load_linear, const std::string& prefix,
                            const ModelConfig& config, DType dtype) {
    const int64_t C = config.hidden_size;
    const int64_t I = config.intermediate_size;

    LinearWeight gate = load_linear(prefix + "gate_proj");
    LinearWeight up = load_linear(prefix + "up_proj");
    require_linear_weight(gate, "gate_proj", I, C, dtype);
    require_linear_weight(up, "up_proj", I, C, dtype);

    MLPWeights w;
    w.gate_up_proj = concat_linear_rows({gate, up});
    w.down_proj = load_linear(prefix + "down_proj");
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

    Tensor embed = file.load("model.embed_tokens.weight");
    require_floating(embed, "embed_tokens");
    const DType weight_dtype = dtype.value_or(embed.dtype());
    if (!is_float_dtype(weight_dtype)) {
        throw std::invalid_argument("model dtype must be floating-point");
    }
    embed = embed.to(weight_dtype);

    const auto load_dense = [&](const std::string& name) {
        Tensor t = file.load(name);
        require_floating(t, name.c_str());
        return t.to(weight_dtype);
    };
    const auto load_linear = [&](const std::string& prefix) {
        return load_linear_weight(file, prefix, checkpoint.gptq, weight_dtype);
    };

    std::vector<TransformerBlockWeights> layers;
    layers.reserve(static_cast<size_t>(config.num_hidden_layers));

    for (int64_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";

        TransformerBlockWeights w;
        w.input_layernorm = load_dense(p + "input_layernorm.weight");
        w.attention =
            load_attention_weights(load_dense, load_linear, p + "self_attn.", config, weight_dtype);
        w.post_attention_layernorm = load_dense(p + "post_attention_layernorm.weight");
        if (config.moe) {
            w.mlp = load_moe_weights(load_dense, p + "mlp.", config, weight_dtype);
        } else {
            w.mlp = load_mlp_weights(load_linear, p + "mlp.", config, weight_dtype);
        }
        layers.push_back(std::move(w));
    }

    Tensor norm = load_dense("model.norm.weight");
    LinearWeight lm_head =
        checkpoint.tie_word_embeddings ? LinearWeight{embed} : load_linear("lm_head");

    return Model(config, std::move(embed), std::move(layers), std::move(norm), std::move(lm_head));
}

}  // namespace llm
