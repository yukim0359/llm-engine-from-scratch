#include "llm/model/config_loader.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "llm/model/json_utils.hpp"
#include "llm/model/model_checks.hpp"

namespace llm {

namespace {

enum class MLPType {
    Dense,
    MoE,
};

struct ModelSpec {
    std::string_view model_type;
    std::string_view architecture;
    bool qk_norm;
    MLPType mlp_type;
};

constexpr ModelSpec kModelSpecs[] = {
    {"llama", "LlamaForCausalLM", false, MLPType::Dense},
    {"mistral", "MistralForCausalLM", false, MLPType::Dense},
    {"qwen3", "Qwen3ForCausalLM", true, MLPType::Dense},
    {"qwen3_moe", "Qwen3MoeForCausalLM", true, MLPType::MoE},
};

MoEConfig parse_moe_config(const nlohmann::json& j) {
    if (j.value("decoder_sparse_step", static_cast<int64_t>(1)) != 1) {
        throw std::invalid_argument("decoder_sparse_step must be 1");
    }
    if (j.contains("mlp_only_layers")) {
        const auto& layers = j.at("mlp_only_layers");
        if (!layers.is_array() || !layers.empty()) {
            throw std::invalid_argument("mlp_only_layers must be empty");
        }
    }
    if (j.contains("shared_expert_intermediate_size") &&
        !j.at("shared_expert_intermediate_size").is_null() &&
        parse_nonnegative_int64(j.at("shared_expert_intermediate_size")) != 0) {
        throw std::invalid_argument("shared expert is not supported");
    }
    if (!j.contains("norm_topk_prob") || !j.at("norm_topk_prob").is_boolean()) {
        throw std::invalid_argument("norm_topk_prob must be a boolean");
    }

    MoEConfig moe;
    moe.num_experts = parse_nonnegative_int64(j.at("num_experts"));
    moe.num_experts_per_tok = parse_nonnegative_int64(j.at("num_experts_per_tok"));
    moe.intermediate_size = parse_nonnegative_int64(j.at("moe_intermediate_size"));
    moe.norm_topk_prob = j.at("norm_topk_prob").get<bool>();
    return moe;
}

int32_t parse_token_id(const nlohmann::json& value) {
    const int64_t id = parse_nonnegative_int64(value);
    if (id > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("token id is too large");
    }
    return static_cast<int32_t>(id);
}

bool require_bool(const nlohmann::json& value, const char* name) {
    if (!value.is_boolean()) {
        throw std::invalid_argument(std::string(name) + " must be a boolean");
    }
    return value.get<bool>();
}

GPTQConfig parse_gptq_config(const nlohmann::json& j) {
    if (j.at("quant_method").get<std::string>() != "gptq") {
        throw std::invalid_argument("unsupported quantization method");
    }
    if (parse_nonnegative_int64(j.at("bits")) != 4) {
        throw std::invalid_argument("GPTQ requires 4 bits");
    }
    const int64_t group_size = parse_nonnegative_int64(j.at("group_size"));
    if (group_size != kInt4SupportedGroupSize) {
        throw std::invalid_argument("unsupported GPTQ group size");
    }
    if (!require_bool(j.at("sym"), "sym")) {
        throw std::invalid_argument("asymmetric GPTQ is not supported");
    }
    if (require_bool(j.at("desc_act"), "desc_act")) {
        throw std::invalid_argument("GPTQ act-order is not supported");
    }
    if (j.value("pack_dtype", std::string{"int32"}) != "int32") {
        throw std::invalid_argument("GPTQ requires INT32 packing");
    }
    if (j.contains("dynamic") && !j.at("dynamic").is_null()) {
        const auto& dynamic = j.at("dynamic");
        const bool empty = (dynamic.is_object() || dynamic.is_array()) && dynamic.empty();
        if (!empty) {
            throw std::invalid_argument("per-layer GPTQ config is not supported");
        }
    }
    if (j.contains("hyb_act") && !j.at("hyb_act").is_null()) {
        const auto& hyb_act = j.at("hyb_act");
        if (!hyb_act.is_boolean() || hyb_act.get<bool>()) {
            throw std::invalid_argument("GPTQ hyb_act is not supported");
        }
    }

    const auto checkpoint_format = j.value("checkpoint_format", std::string{"gptq"});
    GPTQFormat format = GPTQFormat::V1;
    if (checkpoint_format == "gptq") {
        format = GPTQFormat::V1;
    } else if (checkpoint_format == "gptq_v2") {
        format = GPTQFormat::V2;
    } else {
        throw std::invalid_argument("unsupported GPTQ checkpoint format");
    }
    return GPTQConfig{group_size, format};
}

std::optional<GPTQConfig> read_gptq_file(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) {
        return std::nullopt;
    }
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("failed to open config: " + path.string());
    }
    nlohmann::json j;
    file >> j;
    if (!j.is_object()) {
        throw std::invalid_argument("GPTQ config must be an object");
    }
    return parse_gptq_config(j);
}

void accept_gptq_config(std::optional<GPTQConfig>& parsed, const GPTQConfig& config) {
    if (parsed && *parsed != config) {
        throw std::invalid_argument("GPTQ config mismatch");
    }
    parsed = config;
}

// config.json, then quantize_config.json, then the older quant_config.json.
// Every present config must describe the same runtime GPTQ format.
std::optional<GPTQConfig> load_quantization_config(const nlohmann::json& model_json,
                                                   const std::filesystem::path& model_dir) {
    std::optional<GPTQConfig> parsed;
    if (model_json.contains("quantization_config") &&
        !model_json.at("quantization_config").is_null()) {
        const auto& quantization = model_json.at("quantization_config");
        if (!quantization.is_object()) {
            throw std::invalid_argument("GPTQ config must be an object");
        }
        accept_gptq_config(parsed, parse_gptq_config(quantization));
    }
    if (const auto sidecar = read_gptq_file(model_dir / "quantize_config.json")) {
        accept_gptq_config(parsed, *sidecar);
    }
    if (const auto legacy = read_gptq_file(model_dir / "quant_config.json")) {
        accept_gptq_config(parsed, *legacy);
    }
    return parsed;
}

std::vector<int32_t> parse_eos_token_ids(const nlohmann::json& value) {
    if (value.is_number_integer()) {
        return {parse_token_id(value)};
    }
    if (!value.is_array()) {
        throw std::invalid_argument("eos_token_id must be an integer or an array");
    }
    std::vector<int32_t> ids;
    ids.reserve(value.size());
    for (const auto& item : value) {
        ids.push_back(parse_token_id(item));
    }
    return ids;
}

}  // namespace

CheckpointConfig load_config(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("failed to open config: " + path.string());
    }

    nlohmann::json j;
    file >> j;

    const auto model_type = j.at("model_type").get<std::string>();
    const auto it =
        std::ranges::find(kModelSpecs, std::string_view(model_type), &ModelSpec::model_type);
    if (it == std::end(kModelSpecs)) {
        throw std::invalid_argument("unsupported model type: " + model_type);
    }
    const std::string expected_architecture(it->architecture);
    if (j.contains("architectures")) {
        const auto& architectures = j.at("architectures");
        if (!architectures.is_array() || std::find(architectures.begin(), architectures.end(),
                                                   expected_architecture) == architectures.end()) {
            throw std::invalid_argument("unsupported architecture (expected " +
                                        expected_architecture + ")");
        }
    }

    if (model_type == "mistral" && !j.contains("sliding_window")) {
        throw std::invalid_argument("Mistral requires explicit sliding_window");
    }
    if (j.contains("sliding_window") && !j.at("sliding_window").is_null()) {
        throw std::invalid_argument("sliding window attention is not supported");
    }

    if (j.value("hidden_act", std::string{}) != "silu") {
        throw std::invalid_argument("unsupported hidden_act (expected silu)");
    }
    if (j.value("attention_bias", false)) {
        throw std::invalid_argument("attention_bias is not supported");
    }
    if (j.value("mlp_bias", false)) {
        throw std::invalid_argument("mlp_bias is not supported");
    }
    if (j.contains("rope_scaling") && !j["rope_scaling"].is_null()) {
        throw std::invalid_argument("rope_scaling is not supported");
    }
    if (j.contains("rope_parameters") && !j["rope_parameters"].is_null()) {
        throw std::invalid_argument("rope_parameters is not supported");
    }

    ModelConfig c;
    c.vocab_size = parse_nonnegative_int64(j.at("vocab_size"));
    c.hidden_size = parse_nonnegative_int64(j.at("hidden_size"));
    c.intermediate_size = parse_nonnegative_int64(j.at("intermediate_size"));
    c.num_hidden_layers = parse_nonnegative_int64(j.at("num_hidden_layers"));
    c.num_attention_heads = parse_nonnegative_int64(j.at("num_attention_heads"));
    c.num_key_value_heads = j.contains("num_key_value_heads")
                                ? parse_nonnegative_int64(j.at("num_key_value_heads"))
                                : c.num_attention_heads;

    if (c.num_attention_heads <= 0) {
        throw std::invalid_argument("invalid head count");
    }
    if (j.contains("head_dim")) {
        c.head_dim = parse_nonnegative_int64(j.at("head_dim"));
    } else {
        if (c.hidden_size % c.num_attention_heads != 0) {
            throw std::invalid_argument("hidden_size must be divisible by num_attention_heads");
        }
        c.head_dim = c.hidden_size / c.num_attention_heads;
    }
    c.qk_norm = it->qk_norm;
    if (it->mlp_type == MLPType::MoE) {
        c.moe = parse_moe_config(j);
    }
    c.rms_norm_eps = j.at("rms_norm_eps").get<float>();
    c.rope_theta = j.value("rope_theta", 10000.f);
    c.bos_token_id = j.value("bos_token_id", -1);
    if (j.contains("eos_token_id") && !j.at("eos_token_id").is_null()) {
        c.eos_token_ids = parse_eos_token_ids(j.at("eos_token_id"));
    }
    c.max_position_embeddings = parse_nonnegative_int64(j.at("max_position_embeddings"));

    validate_config(c);

    CheckpointConfig result{c, j.value("tie_word_embeddings", false), std::nullopt};
    result.gptq = load_quantization_config(j, path.parent_path());
    if (result.gptq && c.moe) {
        throw std::invalid_argument("quantized MoE is not supported yet");
    }
    return result;
}

void apply_generation_config(ModelConfig& config, const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) {
        return;
    }
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("failed to open config: " + path.string());
    }
    nlohmann::json j;
    file >> j;
    if (!j.contains("eos_token_id") || j.at("eos_token_id").is_null()) {
        return;
    }
    config.eos_token_ids = parse_eos_token_ids(j.at("eos_token_id"));
}

}  // namespace llm
