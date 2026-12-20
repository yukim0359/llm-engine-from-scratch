#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "llm/model/model.hpp"
#include "llm/model/model_loader.hpp"
#include "test_model_utils.hpp"
#include "test_safetensors_utils.hpp"
#include "test_utils.hpp"

namespace {

namespace fs = std::filesystem;
using test_st::host_tensor_from_cuda;
using test_st::HostTensor;
using test_st::write_safetensors_at;

nlohmann::json config_to_json(const ModelConfig& c, bool tie_word_embeddings) {
    nlohmann::json j = {
        {"model_type", c.qk_norm ? "qwen3" : "llama"},
        {"hidden_act", "silu"},
        {"vocab_size", c.vocab_size},
        {"hidden_size", c.hidden_size},
        {"intermediate_size", c.intermediate_size},
        {"num_hidden_layers", c.num_hidden_layers},
        {"num_attention_heads", c.num_attention_heads},
        {"num_key_value_heads", c.num_key_value_heads},
        {"head_dim", c.head_dim},
        {"rms_norm_eps", c.rms_norm_eps},
        {"rope_theta", c.rope_theta},
        {"bos_token_id", c.bos_token_id},
        {"eos_token_id", c.eos_token_ids},
        {"max_position_embeddings", c.max_position_embeddings},
        {"attention_bias", false},
        {"mlp_bias", false},
        {"tie_word_embeddings", tie_word_embeddings},
    };
    if (c.moe) {
        j["model_type"] = "qwen3_moe";
        j["architectures"] = {"Qwen3MoeForCausalLM"};
        j["num_experts"] = c.moe->num_experts;
        j["num_experts_per_tok"] = c.moe->num_experts_per_tok;
        j["moe_intermediate_size"] = c.moe->intermediate_size;
        j["norm_topk_prob"] = c.moe->norm_topk_prob;
        j["decoder_sparse_step"] = 1;
        j["mlp_only_layers"] = nlohmann::json::array();
    }
    return j;
}

void write_config_json(const fs::path& path, const ModelConfig& c, bool tie_word_embeddings) {
    std::ofstream out(path);
    out << config_to_json(c, tie_word_embeddings).dump(2);
    if (!out) {
        throw std::runtime_error("failed to write config.json");
    }
}

std::vector<HostTensor> weights_to_host_tensors(const ModelConfig& c, const ModelWeights& w,
                                                bool tie_word_embeddings) {
    std::vector<HostTensor> tensors;
    tensors.push_back(host_tensor_from_cuda<float>("model.embed_tokens.weight", w.embed_tokens));

    for (int64_t i = 0; i < c.num_hidden_layers; ++i) {
        const auto& layer = w.layers[static_cast<size_t>(i)];
        const std::string p = "model.layers." + std::to_string(i) + ".";
        tensors.push_back(
            host_tensor_from_cuda<float>(p + "input_layernorm.weight", layer.input_layernorm));

        const int64_t Q = c.num_attention_heads * c.head_dim;
        const int64_t KV = c.num_key_value_heads * c.head_dim;
        const Tensor& qkv = std::get<Tensor>(layer.attention.qkv_proj);
        tensors.push_back(
            host_tensor_from_cuda<float>(p + "self_attn.q_proj.weight", qkv.narrow(0, 0, Q)));
        tensors.push_back(
            host_tensor_from_cuda<float>(p + "self_attn.k_proj.weight", qkv.narrow(0, Q, KV)));
        tensors.push_back(
            host_tensor_from_cuda<float>(p + "self_attn.v_proj.weight", qkv.narrow(0, Q + KV, KV)));
        if (layer.attention.qk_norm) {
            tensors.push_back(host_tensor_from_cuda<float>(p + "self_attn.q_norm.weight",
                                                           layer.attention.qk_norm->q));
            tensors.push_back(host_tensor_from_cuda<float>(p + "self_attn.k_norm.weight",
                                                           layer.attention.qk_norm->k));
        }
        tensors.push_back(host_tensor_from_cuda<float>(p + "self_attn.o_proj.weight",
                                                       std::get<Tensor>(layer.attention.o_proj)));
        tensors.push_back(host_tensor_from_cuda<float>(p + "post_attention_layernorm.weight",
                                                       layer.post_attention_layernorm));
        if (c.moe) {
            const auto& moe = std::get<MoEWeights>(layer.mlp);
            const int64_t C = c.hidden_size;
            const int64_t E = c.moe->num_experts;
            const int64_t I = c.moe->intermediate_size;
            tensors.push_back(host_tensor_from_cuda<float>(p + "mlp.gate.weight", moe.router));
            for (int64_t e = 0; e < E; ++e) {
                const std::string expert = p + "mlp.experts." + std::to_string(e) + ".";
                const Tensor gate_up = moe.gate_up_proj.narrow(0, e, 1).view({2 * I, C});
                tensors.push_back(host_tensor_from_cuda<float>(expert + "gate_proj.weight",
                                                               gate_up.narrow(0, 0, I)));
                tensors.push_back(host_tensor_from_cuda<float>(expert + "up_proj.weight",
                                                               gate_up.narrow(0, I, I)));
                tensors.push_back(host_tensor_from_cuda<float>(
                    expert + "down_proj.weight", moe.down_proj.narrow(0, e, 1).view({C, I})));
            }
        } else {
            const auto& mlp = std::get<MLPWeights>(layer.mlp);
            const int64_t I = c.intermediate_size;
            const Tensor& gate_up = std::get<Tensor>(mlp.gate_up_proj);
            tensors.push_back(
                host_tensor_from_cuda<float>(p + "mlp.gate_proj.weight", gate_up.narrow(0, 0, I)));
            tensors.push_back(
                host_tensor_from_cuda<float>(p + "mlp.up_proj.weight", gate_up.narrow(0, I, I)));
            tensors.push_back(host_tensor_from_cuda<float>(p + "mlp.down_proj.weight",
                                                           std::get<Tensor>(mlp.down_proj)));
        }
    }

    tensors.push_back(host_tensor_from_cuda<float>("model.norm.weight", w.norm));
    if (!tie_word_embeddings) {
        tensors.push_back(host_tensor_from_cuda<float>("lm_head.weight", w.lm_head));
    }
    return tensors;
}

fs::path write_checkpoint(const std::string& dirname, const ModelConfig& c, const ModelWeights& w,
                          bool tie_word_embeddings) {
    const fs::path dir = fs::temp_directory_path() / dirname;
    fs::create_directories(dir);
    write_config_json(dir / "config.json", c, tie_word_embeddings);
    write_safetensors_at(dir / "model.safetensors",
                         weights_to_host_tensors(c, w, tie_word_embeddings));
    return dir;
}

void expect_logits_equal(const Tensor& actual, const Tensor& expected) {
    ASSERT_EQ(actual.shape(), expected.shape());
    ASSERT_EQ(actual.dtype(), expected.dtype());

    const auto a = actual.to_host<float>();
    const auto e = expected.to_host<float>();
    ASSERT_EQ(a.size(), e.size());

    const auto [atol, rtol] = tolerances(DType::FP32);
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_NEAR(a[i], e[i], atol + rtol * std::abs(e[i])) << "index = " << i;
    }
}

}  // namespace

TEST(ModelLoaderTest, LoadModel) {
    const auto cfg = tiny_config(/*layers=*/2);
    const ModelWeights weights = make_model_weights<float>(cfg, /*seed=*/3);
    const fs::path dir = write_checkpoint("model_loader_ok", cfg, weights, /*tie=*/false);

    Model direct(cfg, weights.embed_tokens, weights.layers, weights.norm, weights.lm_head);
    Model loaded = load_model(dir);

    auto ids = Tensor::from_host({1, 4}, std::vector<int32_t>{1, 2, 3, 4}, Device::Cuda);
    auto pos = Tensor::from_host({1, 4}, std::vector<int32_t>{0, 1, 2, 3}, Device::Cuda);

    expect_logits_equal(loaded.forward(ids, pos), direct.forward(ids, pos));
    fs::remove_all(dir);
}

TEST(ModelLoaderTest, TiedWeights) {
    const auto cfg = tiny_config(/*layers=*/2);
    const ModelWeights weights =
        make_model_weights<float>(cfg, /*seed=*/11, /*tie_word_embeddings=*/true);
    const fs::path dir = write_checkpoint("model_loader_tied", cfg, weights, /*tie=*/true);

    Model direct(cfg, weights.embed_tokens, weights.layers, weights.norm, weights.lm_head);
    Model loaded = load_model(dir);

    auto ids = Tensor::from_host({1, 3}, std::vector<int32_t>{5, 6, 7}, Device::Cuda);
    auto pos = Tensor::from_host({1, 3}, std::vector<int32_t>{0, 1, 2}, Device::Cuda);

    expect_logits_equal(loaded.forward(ids, pos), direct.forward(ids, pos));
    fs::remove_all(dir);
}

TEST(ModelLoaderTest, QkNormWeights) {
    auto cfg = tiny_config(/*layers=*/1);
    cfg.qk_norm = true;
    cfg.hidden_size = 12;
    const ModelWeights weights = make_model_weights<float>(cfg, /*seed=*/7);
    const fs::path dir = write_checkpoint("model_loader_qk_norm", cfg, weights, /*tie=*/false);

    Model direct(cfg, weights.embed_tokens, weights.layers, weights.norm, weights.lm_head);
    Model loaded = load_model(dir);

    auto ids = Tensor::from_host({1, 3}, std::vector<int32_t>{1, 2, 3}, Device::Cuda);
    auto pos = Tensor::from_host({1, 3}, std::vector<int32_t>{0, 1, 2}, Device::Cuda);
    expect_logits_equal(loaded.forward(ids, pos), direct.forward(ids, pos));
    fs::remove_all(dir);
}

TEST(ModelLoaderTest, MissingQkNormWeight) {
    auto cfg = tiny_config(/*layers=*/1);
    cfg.qk_norm = true;
    const ModelWeights weights = make_model_weights<float>(cfg, /*seed=*/8);
    auto tensors = weights_to_host_tensors(cfg, weights, /*tie=*/false);
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                 [](const HostTensor& t) {
                                     return t.name.find("self_attn.q_norm.weight") !=
                                            std::string::npos;
                                 }),
                  tensors.end());

    const fs::path dir = fs::temp_directory_path() / "model_loader_missing_qk_norm";
    fs::create_directories(dir);
    write_config_json(dir / "config.json", cfg, /*tie=*/false);
    write_safetensors_at(dir / "model.safetensors", tensors);

    EXPECT_THROW(load_model(dir), std::out_of_range);
    fs::remove_all(dir);
}

TEST(ModelLoaderTest, MissingWeight) {
    const auto cfg = tiny_config(/*layers=*/1);
    ModelWeights weights = make_model_weights<float>(cfg, /*seed=*/21);
    auto tensors = weights_to_host_tensors(cfg, weights, /*tie=*/false);
    // Drop lm_head.weight
    tensors.pop_back();

    const fs::path dir = fs::temp_directory_path() / "model_loader_missing";
    fs::create_directories(dir);
    write_config_json(dir / "config.json", cfg, /*tie=*/false);
    write_safetensors_at(dir / "model.safetensors", tensors);

    EXPECT_THROW(load_model(dir), std::out_of_range);
    fs::remove_all(dir);
}

TEST(ModelLoaderTest, InvalidWeightShape) {
    const auto cfg = tiny_config(/*layers=*/1);
    ModelWeights weights = make_model_weights<float>(cfg, /*seed=*/31);
    auto tensors = weights_to_host_tensors(cfg, weights, /*tie=*/false);

    // Corrupt embed_tokens shape: keep bytes, claim wrong shape that still matches nbytes.
    // [V, C] = [32, 16] -> 512 floats; use [16, 32] instead (same numel, fails Model checks).
    for (auto& t : tensors) {
        if (t.name == "model.embed_tokens.weight") {
            t.shape = {cfg.hidden_size, cfg.vocab_size};
            break;
        }
    }

    const fs::path dir = fs::temp_directory_path() / "model_loader_bad_shape";
    fs::create_directories(dir);
    write_config_json(dir / "config.json", cfg, /*tie=*/false);
    write_safetensors_at(dir / "model.safetensors", tensors);

    EXPECT_THROW(load_model(dir), std::invalid_argument);
    fs::remove_all(dir);
}

TEST(ModelLoaderTest, MoeWeights) {
    auto cfg = tiny_config(/*layers=*/1);
    cfg.qk_norm = true;
    cfg.moe = MoEConfig{2, 1, 4, true};
    const ModelWeights weights = make_model_weights<float>(cfg, /*seed=*/9);
    const fs::path dir = write_checkpoint("model_loader_moe", cfg, weights, /*tie=*/false);

    Model direct(cfg, weights.embed_tokens, weights.layers, weights.norm, weights.lm_head);
    Model loaded = load_model(dir);

    auto ids = Tensor::from_host({1, 3}, std::vector<int32_t>{1, 2, 3}, Device::Cuda);
    auto pos = Tensor::from_host({1, 3}, std::vector<int32_t>{0, 1, 2}, Device::Cuda);
    expect_logits_equal(loaded.forward(ids, pos), direct.forward(ids, pos));
    fs::remove_all(dir);
}
