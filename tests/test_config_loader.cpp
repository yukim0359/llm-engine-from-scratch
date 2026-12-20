#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "llm/model/config_loader.hpp"

using namespace llm;

namespace {

namespace fs = std::filesystem;

fs::path write_config(const std::string& name, const nlohmann::json& j) {
    const fs::path path = fs::temp_directory_path() / name;
    std::ofstream out(path);
    out << j.dump(2);
    return path;
}

nlohmann::json valid_tinyllama_config() {
    return {
        {"model_type", "llama"},
        {"hidden_act", "silu"},
        {"vocab_size", 32000},
        {"hidden_size", 2048},
        {"intermediate_size", 5632},
        {"num_hidden_layers", 22},
        {"num_attention_heads", 32},
        {"num_key_value_heads", 4},
        {"rms_norm_eps", 1e-5},
        {"rope_theta", 10000.0},
        {"bos_token_id", 1},
        {"eos_token_id", 2},
        {"max_position_embeddings", 2048},
        {"attention_bias", false},
        {"mlp_bias", false},
        {"tie_word_embeddings", false},
    };
}

nlohmann::json valid_mistral_config() {
    return {
        {"architectures", {"MistralForCausalLM"}},
        {"attention_dropout", 0.0},
        {"bos_token_id", 1},
        {"eos_token_id", 2},
        {"hidden_act", "silu"},
        {"hidden_size", 4096},
        {"initializer_range", 0.02},
        {"intermediate_size", 14336},
        {"max_position_embeddings", 32768},
        {"model_type", "mistral"},
        {"num_attention_heads", 32},
        {"num_hidden_layers", 32},
        {"num_key_value_heads", 8},
        {"rms_norm_eps", 1e-5},
        {"rope_theta", 1000000.0},
        {"sliding_window", nullptr},
        {"tie_word_embeddings", false},
        {"torch_dtype", "bfloat16"},
        {"transformers_version", "4.42.0.dev0"},
        {"use_cache", true},
        {"vocab_size", 32768},
    };
}

nlohmann::json valid_qwen3_config() {
    return {
        {"architectures", {"Qwen3ForCausalLM"}},
        {"attention_bias", false},
        {"attention_dropout", 0.0},
        {"bos_token_id", 151643},
        {"eos_token_id", 151645},
        {"head_dim", 128},
        {"hidden_act", "silu"},
        {"hidden_size", 4096},
        {"initializer_range", 0.02},
        {"intermediate_size", 12288},
        {"max_position_embeddings", 40960},
        {"model_type", "qwen3"},
        {"num_attention_heads", 32},
        {"num_hidden_layers", 36},
        {"num_key_value_heads", 8},
        {"rms_norm_eps", 1e-6},
        {"rope_scaling", nullptr},
        {"rope_theta", 1000000.0},
        {"sliding_window", nullptr},
        {"tie_word_embeddings", false},
        {"vocab_size", 151936},
    };
}

}  // namespace

TEST(ConfigLoaderTest, LoadTinyLlamaLike) {
    const auto path = write_config("cfg_ok.json", valid_tinyllama_config());
    const CheckpointConfig ckpt = load_config(path);

    EXPECT_EQ(ckpt.model.vocab_size, 32000);
    EXPECT_EQ(ckpt.model.hidden_size, 2048);
    EXPECT_EQ(ckpt.model.intermediate_size, 5632);
    EXPECT_EQ(ckpt.model.num_hidden_layers, 22);
    EXPECT_EQ(ckpt.model.num_attention_heads, 32);
    EXPECT_EQ(ckpt.model.num_key_value_heads, 4);
    EXPECT_EQ(ckpt.model.head_dim, 64);
    EXPECT_FLOAT_EQ(ckpt.model.rms_norm_eps, 1e-5f);
    EXPECT_FLOAT_EQ(ckpt.model.rope_theta, 10000.f);
    EXPECT_EQ(ckpt.model.bos_token_id, 1);
    EXPECT_EQ(ckpt.model.eos_token_ids, (std::vector<int32_t>{2}));
    EXPECT_EQ(ckpt.model.max_position_embeddings, 2048);
    EXPECT_FALSE(ckpt.model.qk_norm);
    EXPECT_FALSE(ckpt.tie_word_embeddings);
    EXPECT_FALSE(ckpt.gptq.has_value());
    fs::remove(path);
}

TEST(ConfigLoaderTest, LoadMistralConfig) {
    const auto path = write_config("cfg_mistral.json", valid_mistral_config());
    const CheckpointConfig ckpt = load_config(path);

    EXPECT_EQ(ckpt.model.vocab_size, 32768);
    EXPECT_EQ(ckpt.model.hidden_size, 4096);
    EXPECT_EQ(ckpt.model.intermediate_size, 14336);
    EXPECT_EQ(ckpt.model.num_hidden_layers, 32);
    EXPECT_EQ(ckpt.model.num_attention_heads, 32);
    EXPECT_EQ(ckpt.model.num_key_value_heads, 8);
    EXPECT_EQ(ckpt.model.head_dim, 128);
    EXPECT_FLOAT_EQ(ckpt.model.rms_norm_eps, 1e-5f);
    EXPECT_FLOAT_EQ(ckpt.model.rope_theta, 1000000.f);
    EXPECT_EQ(ckpt.model.bos_token_id, 1);
    EXPECT_EQ(ckpt.model.eos_token_ids, (std::vector<int32_t>{2}));
    EXPECT_EQ(ckpt.model.max_position_embeddings, 32768);
    EXPECT_FALSE(ckpt.model.qk_norm);
    EXPECT_FALSE(ckpt.tie_word_embeddings);
    fs::remove(path);
}

TEST(ConfigLoaderTest, LoadQwen3Config) {
    const auto path = write_config("cfg_qwen3.json", valid_qwen3_config());
    const CheckpointConfig ckpt = load_config(path);

    EXPECT_EQ(ckpt.model.vocab_size, 151936);
    EXPECT_EQ(ckpt.model.hidden_size, 4096);
    EXPECT_EQ(ckpt.model.intermediate_size, 12288);
    EXPECT_EQ(ckpt.model.num_hidden_layers, 36);
    EXPECT_EQ(ckpt.model.num_attention_heads, 32);
    EXPECT_EQ(ckpt.model.num_key_value_heads, 8);
    EXPECT_EQ(ckpt.model.head_dim, 128);
    EXPECT_FLOAT_EQ(ckpt.model.rms_norm_eps, 1e-6f);
    EXPECT_FLOAT_EQ(ckpt.model.rope_theta, 1000000.f);
    EXPECT_EQ(ckpt.model.bos_token_id, 151643);
    EXPECT_EQ(ckpt.model.eos_token_ids, (std::vector<int32_t>{151645}));
    EXPECT_EQ(ckpt.model.max_position_embeddings, 40960);
    EXPECT_TRUE(ckpt.model.qk_norm);
    EXPECT_FALSE(ckpt.model.moe.has_value());
    EXPECT_FALSE(ckpt.tie_word_embeddings);
    fs::remove(path);
}

nlohmann::json valid_qwen3_moe_config() {
    auto j = valid_qwen3_config();
    j["architectures"] = {"Qwen3MoeForCausalLM"};
    j["model_type"] = "qwen3_moe";
    j["hidden_size"] = 2048;
    j["intermediate_size"] = 6144;
    j["num_hidden_layers"] = 48;
    j["num_attention_heads"] = 32;
    j["num_key_value_heads"] = 4;
    j["moe_intermediate_size"] = 768;
    j["num_experts"] = 128;
    j["num_experts_per_tok"] = 8;
    j["norm_topk_prob"] = true;
    j["decoder_sparse_step"] = 1;
    j["mlp_only_layers"] = nlohmann::json::array();
    return j;
}

TEST(ConfigLoaderTest, LoadQwen3MoeConfig) {
    const auto path = write_config("cfg_qwen3_moe.json", valid_qwen3_moe_config());
    const CheckpointConfig ckpt = load_config(path);

    EXPECT_EQ(ckpt.model.hidden_size, 2048);
    EXPECT_EQ(ckpt.model.intermediate_size, 6144);
    EXPECT_EQ(ckpt.model.num_hidden_layers, 48);
    EXPECT_EQ(ckpt.model.num_attention_heads, 32);
    EXPECT_EQ(ckpt.model.num_key_value_heads, 4);
    EXPECT_EQ(ckpt.model.head_dim, 128);
    EXPECT_TRUE(ckpt.model.qk_norm);
    ASSERT_TRUE(ckpt.model.moe.has_value());
    EXPECT_EQ(ckpt.model.moe->num_experts, 128);
    EXPECT_EQ(ckpt.model.moe->num_experts_per_tok, 8);
    EXPECT_EQ(ckpt.model.moe->intermediate_size, 768);
    EXPECT_TRUE(ckpt.model.moe->norm_topk_prob);
    fs::remove(path);
}

TEST(ConfigLoaderTest, RejectsPartialMoeLayout) {
    {
        auto j = valid_qwen3_moe_config();
        j["decoder_sparse_step"] = 2;
        const auto path = write_config("cfg_qwen3_moe_step.json", j);
        EXPECT_THROW(load_config(path), std::invalid_argument);
        fs::remove(path);
    }
    {
        auto j = valid_qwen3_moe_config();
        j["mlp_only_layers"] = {0};
        const auto path = write_config("cfg_qwen3_moe_dense_layer.json", j);
        EXPECT_THROW(load_config(path), std::invalid_argument);
        fs::remove(path);
    }
    {
        auto j = valid_qwen3_moe_config();
        j.erase("norm_topk_prob");
        const auto path = write_config("cfg_qwen3_moe_norm.json", j);
        EXPECT_THROW(load_config(path), std::invalid_argument);
        fs::remove(path);
    }
}

TEST(ConfigLoaderTest, HeadDimIndependentOfHiddenSize) {
    auto j = valid_qwen3_config();
    j["hidden_size"] = 2048;
    j["num_attention_heads"] = 32;
    j["head_dim"] = 128;
    const auto path = write_config("cfg_qwen3_wide_heads.json", j);
    const CheckpointConfig ckpt = load_config(path);
    EXPECT_EQ(ckpt.model.hidden_size, 2048);
    EXPECT_EQ(ckpt.model.head_dim, 128);
    fs::remove(path);
}

TEST(ConfigLoaderTest, UnsupportedSlidingWindow) {
    {
        auto j = valid_mistral_config();
        j["sliding_window"] = 4096;
        const auto path = write_config("cfg_sw_enabled.json", j);
        EXPECT_THROW(load_config(path), std::invalid_argument);
        fs::remove(path);
    }
    {
        auto j = valid_mistral_config();
        j.erase("sliding_window");
        const auto path = write_config("cfg_sw_missing.json", j);
        EXPECT_THROW(load_config(path), std::invalid_argument);
        fs::remove(path);
    }
}

TEST(ConfigLoaderTest, UnsupportedModelType) {
    auto j = valid_tinyllama_config();
    j["model_type"] = "gpt2";
    const auto path = write_config("cfg_bad_type.json", j);
    EXPECT_THROW(load_config(path), std::invalid_argument);
    fs::remove(path);
}

TEST(ConfigLoaderTest, InvalidConfig) {
    {
        auto j = valid_tinyllama_config();
        j["hidden_act"] = "gelu";
        const auto path = write_config("cfg_bad_act.json", j);
        EXPECT_THROW(load_config(path), std::invalid_argument);
        fs::remove(path);
    }
    {
        auto j = valid_tinyllama_config();
        j["attention_bias"] = true;
        const auto path = write_config("cfg_attn_bias.json", j);
        EXPECT_THROW(load_config(path), std::invalid_argument);
        fs::remove(path);
    }
    {
        auto j = valid_tinyllama_config();
        j["rope_scaling"] = {{"type", "linear"}, {"factor", 2.0}};
        const auto path = write_config("cfg_rope_scaling.json", j);
        EXPECT_THROW(load_config(path), std::invalid_argument);
        fs::remove(path);
    }
    {
        auto j = valid_tinyllama_config();
        j["rope_parameters"] = {{"type", "default"}};
        const auto path = write_config("cfg_rope_params.json", j);
        EXPECT_THROW(load_config(path), std::invalid_argument);
        fs::remove(path);
    }
    {
        auto j = valid_tinyllama_config();
        j["hidden_size"] = 2048.5;
        const auto path = write_config("cfg_non_int.json", j);
        EXPECT_THROW(load_config(path), std::invalid_argument);
        fs::remove(path);
    }
    {
        auto j = valid_tinyllama_config();
        j["head_dim"] = 64.5;
        const auto path = write_config("cfg_non_int_head_dim.json", j);
        EXPECT_THROW(load_config(path), std::invalid_argument);
        fs::remove(path);
    }
}

TEST(ConfigLoaderTest, EosTokenIdArray) {
    auto j = valid_tinyllama_config();
    j["eos_token_id"] = {10, 11};
    const auto path = write_config("cfg_eos_array.json", j);
    const CheckpointConfig ckpt = load_config(path);
    EXPECT_EQ(ckpt.model.eos_token_ids, (std::vector<int32_t>{10, 11}));
    fs::remove(path);
}

TEST(ConfigLoaderTest, InvalidEosTokenId) {
    auto j = valid_tinyllama_config();
    j["eos_token_id"] = "2";
    const auto path = write_config("cfg_eos_string.json", j);
    EXPECT_THROW(load_config(path), std::invalid_argument);
    fs::remove(path);

    j["eos_token_id"] = -1;
    const auto negative = write_config("cfg_eos_negative.json", j);
    EXPECT_THROW(load_config(negative), std::invalid_argument);
    fs::remove(negative);

    j["eos_token_id"] = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    const auto too_large = write_config("cfg_eos_too_large.json", j);
    EXPECT_THROW(load_config(too_large), std::invalid_argument);
    fs::remove(too_large);
}

TEST(ConfigLoaderTest, GenerationConfigOverridesEos) {
    const fs::path dir = fs::temp_directory_path() / "llm-generation-config";
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        std::ofstream config(dir / "config.json");
        config << valid_tinyllama_config().dump(2);
        std::ofstream generation(dir / "generation_config.json");
        generation << nlohmann::json{{"eos_token_id", {151645, 151643}}, {"temperature", 0.6}}.dump(
            2);
    }

    ModelConfig config = load_config(dir / "config.json").model;
    EXPECT_EQ(config.eos_token_ids, (std::vector<int32_t>{2}));
    apply_generation_config(config, dir / "generation_config.json");
    EXPECT_EQ(config.eos_token_ids, (std::vector<int32_t>{151645, 151643}));

    {
        std::ofstream generation(dir / "generation_config.json");
        generation << nlohmann::json{{"eos_token_id", 7}}.dump(2);
    }
    apply_generation_config(config, dir / "generation_config.json");
    EXPECT_EQ(config.eos_token_ids, (std::vector<int32_t>{7}));

    apply_generation_config(config, dir / "missing_generation_config.json");
    EXPECT_EQ(config.eos_token_ids, (std::vector<int32_t>{7}));
    fs::remove_all(dir);
}

nlohmann::json valid_gptq_json(const std::string& format = "gptq") {
    return {
        {"bits", 4},
        {"group_size", 128},
        {"desc_act", false},
        {"sym", true},
        {"quant_method", "gptq"},
        {"checkpoint_format", format},
        {"pack_dtype", "int32"},
    };
}

fs::path write_config_dir(const std::string& name, const nlohmann::json& config,
                          const nlohmann::json* quantize = nullptr,
                          const nlohmann::json* legacy = nullptr) {
    const fs::path dir = fs::temp_directory_path() / name;
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        std::ofstream out(dir / "config.json");
        out << config.dump(2);
    }
    if (quantize != nullptr) {
        std::ofstream out(dir / "quantize_config.json");
        out << quantize->dump(2);
    }
    if (legacy != nullptr) {
        std::ofstream out(dir / "quant_config.json");
        out << legacy->dump(2);
    }
    return dir;
}

TEST(ConfigLoaderTest, LoadGptqV1) {
    auto j = valid_qwen3_config();
    j["quantization_config"] = valid_gptq_json();
    const fs::path dir = write_config_dir("cfg_gptq_v1", j);
    const CheckpointConfig ckpt = load_config(dir / "config.json");
    ASSERT_TRUE(ckpt.gptq.has_value());
    EXPECT_EQ(ckpt.gptq->group_size, 128);
    EXPECT_EQ(ckpt.gptq->format, GPTQFormat::V1);
    fs::remove_all(dir);
}

TEST(ConfigLoaderTest, LoadGptqV2) {
    auto j = valid_qwen3_config();
    j["quantization_config"] = valid_gptq_json("gptq_v2");
    const fs::path dir = write_config_dir("cfg_gptq_v2", j);
    const CheckpointConfig ckpt = load_config(dir / "config.json");
    ASSERT_TRUE(ckpt.gptq.has_value());
    EXPECT_EQ(ckpt.gptq->format, GPTQFormat::V2);
    fs::remove_all(dir);
}

TEST(ConfigLoaderTest, LoadGptqFromSidecar) {
    const nlohmann::json quant = valid_gptq_json();
    const fs::path quantize_only =
        write_config_dir("cfg_gptq_sidecar", valid_qwen3_config(), &quant);
    EXPECT_EQ(load_config(quantize_only / "config.json").gptq->format, GPTQFormat::V1);
    fs::remove_all(quantize_only);

    const fs::path legacy_only =
        write_config_dir("cfg_gptq_legacy", valid_qwen3_config(), nullptr, &quant);
    EXPECT_EQ(load_config(legacy_only / "config.json").gptq->format, GPTQFormat::V1);
    fs::remove_all(legacy_only);
}

TEST(ConfigLoaderTest, GptqConfigsMustMatch) {
    auto j = valid_qwen3_config();
    const nlohmann::json quant = valid_gptq_json();
    j["quantization_config"] = quant;
    const fs::path dir = write_config_dir("cfg_gptq_match", j, &quant);
    EXPECT_EQ(load_config(dir / "config.json").gptq->format, GPTQFormat::V1);
    fs::remove_all(dir);

    j["quantization_config"] = valid_gptq_json("gptq_v2");
    const fs::path mismatch = write_config_dir("cfg_gptq_mismatch", j, &quant);
    EXPECT_THROW(load_config(mismatch / "config.json"), std::invalid_argument);
    fs::remove_all(mismatch);
}

TEST(ConfigLoaderTest, RejectsUnsupportedGptq) {
    const auto reject = [](nlohmann::json quant, const std::string& name) {
        auto j = valid_qwen3_config();
        j["quantization_config"] = std::move(quant);
        const fs::path dir = write_config_dir(name, j);
        EXPECT_THROW(load_config(dir / "config.json"), std::invalid_argument);
        fs::remove_all(dir);
    };
    {
        auto quant = valid_gptq_json();
        quant["bits"] = 8;
        reject(quant, "cfg_gptq_bits");
    }
    {
        auto quant = valid_gptq_json();
        quant["group_size"] = 64;
        reject(quant, "cfg_gptq_group");
    }
    {
        auto quant = valid_gptq_json();
        quant["desc_act"] = true;
        reject(quant, "cfg_gptq_act");
    }
    {
        auto quant = valid_gptq_json();
        quant["sym"] = false;
        reject(quant, "cfg_gptq_sym");
    }
    {
        auto quant = valid_gptq_json();
        quant["quant_method"] = "awq";
        reject(quant, "cfg_gptq_method");
    }
    {
        auto quant = valid_gptq_json();
        quant["checkpoint_format"] = "marlin";
        reject(quant, "cfg_gptq_format");
    }
    {
        auto quant = valid_gptq_json();
        quant["pack_dtype"] = "int8";
        reject(quant, "cfg_gptq_pack");
    }
    {
        auto quant = valid_gptq_json();
        quant["dynamic"] = {{"model.layers.0.self_attn.q_proj", {{"bits", 8}}}};
        reject(quant, "cfg_gptq_dynamic");
    }
    {
        auto quant = valid_gptq_json();
        quant["hyb_act"] = true;
        reject(quant, "cfg_gptq_hyb");
    }
}

TEST(ConfigLoaderTest, RejectsQuantizedMoe) {
    auto j = valid_qwen3_moe_config();
    j["quantization_config"] = valid_gptq_json();
    const fs::path dir = write_config_dir("cfg_gptq_moe", j);
    EXPECT_THROW(load_config(dir / "config.json"), std::invalid_argument);
    fs::remove_all(dir);
}
