#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "model.hpp"
#include "test_utils.hpp"

namespace {

ModelConfig tiny_config(int64_t layers = 1) {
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
    w.q_proj = rand_weight<T>({Hq * D, C}, seed++);
    w.k_proj = rand_weight<T>({Hkv * D, C}, seed++);
    w.v_proj = rand_weight<T>({Hkv * D, C}, seed++);
    w.o_proj = rand_weight<T>({C, Hq * D}, seed++);
    w.post_attention_layernorm = rand_weight<T>({C}, seed++);
    w.gate_proj = rand_weight<T>({I, C}, seed++);
    w.up_proj = rand_weight<T>({I, C}, seed++);
    w.down_proj = rand_weight<T>({C, I}, seed++);
    return w;
}

template <typename T>
Model make_model(const ModelConfig& c, uint32_t seed = 0) {
    const int64_t V = c.vocab_size;
    const int64_t C = c.hidden_size;

    auto embed = rand_weight<T>({V, C}, seed++);
    std::vector<TransformerBlockWeights> layers;
    layers.reserve(static_cast<size_t>(c.num_hidden_layers));
    for (int64_t i = 0; i < c.num_hidden_layers; ++i) {
        layers.push_back(make_block_weights<T>(c, seed + 100u * static_cast<uint32_t>(i)));
    }
    auto norm = rand_weight<T>({C}, seed + 1000);
    auto lm_head = rand_weight<T>({V, C}, seed + 1001);
    return Model(c, std::move(embed), std::move(layers), std::move(norm), std::move(lm_head));
}

}  // namespace

template <typename T>
class ModelTest : public ::testing::Test {};

using ModelTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(ModelTest, ModelTypes);

TYPED_TEST(ModelTest, TransformerBlockShape) {
    const auto cfg = tiny_config();
    const auto w = make_block_weights<TypeParam>(cfg, 0);

    constexpr int64_t B = 2;
    constexpr int64_t S = 3;
    auto x = rand_weight<TypeParam>({B, S, cfg.hidden_size}, 7);
    auto pos = Tensor::from_host({B, S}, std::vector<int32_t>{0, 1, 2, 0, 1, 2}, Device::Cuda);

    Tensor y = transformer_block(x, pos, w, cfg);
    EXPECT_EQ(y.shape(), (std::vector<int64_t>{B, S, cfg.hidden_size}));
    EXPECT_EQ(y.dtype(), DTypeTraits<TypeParam>::value);
    EXPECT_EQ(y.device(), Device::Cuda);

    const auto host = y.template to_host<TypeParam>();
    for (const auto& v : host) {
        EXPECT_TRUE(std::isfinite(to_f32(v)));
    }
}

TYPED_TEST(ModelTest, TransformerBlockEmptySequence) {
    const auto cfg = tiny_config();
    const auto w = make_block_weights<TypeParam>(cfg, 1);

    auto x = rand_weight<TypeParam>({1, 0, cfg.hidden_size}, 0);
    auto pos = Tensor::from_host({1, 0}, std::vector<int32_t>{}, Device::Cuda);
    Tensor y = transformer_block(x, pos, w, cfg);
    EXPECT_EQ(y.shape(), (std::vector<int64_t>{1, 0, cfg.hidden_size}));
}

TYPED_TEST(ModelTest, ForwardLogitsShape) {
    const auto cfg = tiny_config(/*layers=*/2);
    Model model = make_model<TypeParam>(cfg, 3);

    constexpr int64_t B = 1;
    constexpr int64_t S = 4;
    auto ids = Tensor::from_host({B, S}, std::vector<int32_t>{1, 2, 3, 4}, Device::Cuda);
    auto pos = Tensor::from_host({B, S}, std::vector<int32_t>{0, 1, 2, 3}, Device::Cuda);

    Tensor logits = model.forward(ids, pos);
    EXPECT_EQ(logits.shape(), (std::vector<int64_t>{B, S, cfg.vocab_size}));
    EXPECT_EQ(logits.dtype(), DTypeTraits<TypeParam>::value);

    const auto host = logits.template to_host<TypeParam>();
    for (const auto& v : host) {
        EXPECT_TRUE(std::isfinite(to_f32(v)));
    }
}

TYPED_TEST(ModelTest, ForwardDecodeStep) {
    // KV-cache-free decode: full prefix each step (Sq grows).
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<TypeParam>(cfg, 9);

    auto ids = Tensor::from_host({1, 1}, std::vector<int32_t>{7}, Device::Cuda);
    auto pos = Tensor::from_host({1, 1}, std::vector<int32_t>{0}, Device::Cuda);
    auto logits1 = model.forward(ids, pos);
    EXPECT_EQ(logits1.shape(), (std::vector<int64_t>{1, 1, cfg.vocab_size}));

    ids = Tensor::from_host({1, 2}, std::vector<int32_t>{7, 11}, Device::Cuda);
    pos = Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda);
    auto logits2 = model.forward(ids, pos);
    EXPECT_EQ(logits2.shape(), (std::vector<int64_t>{1, 2, cfg.vocab_size}));

    // Causality: appending a future token must not change earlier logits.
    const auto h1 = logits1.template to_host<TypeParam>();
    const auto h2 = logits2.template to_host<TypeParam>();
    const auto [atol, rtol] = tolerances(DTypeTraits<TypeParam>::value);

    ASSERT_EQ(h1.size(), static_cast<size_t>(cfg.vocab_size));
    ASSERT_EQ(h2.size(), static_cast<size_t>(2 * cfg.vocab_size));

    for (size_t i = 0; i < h1.size(); ++i) {
        const float expected = to_f32(h1[i]);
        EXPECT_NEAR(to_f32(h2[i]), expected, atol + rtol * std::abs(expected))
            << "vocab index = " << i;
    }
}

TEST(ModelErrorTest, LayerCountMismatch) {
    auto cfg = tiny_config(/*layers=*/2);
    cfg.num_hidden_layers = 2;
    auto w = make_block_weights<float>(cfg, 0);
    EXPECT_THROW(Model(cfg, rand_weight<float>({cfg.vocab_size, cfg.hidden_size}, 0),
                       std::vector<TransformerBlockWeights>{std::move(w)},
                       rand_weight<float>({cfg.hidden_size}, 1),
                       rand_weight<float>({cfg.vocab_size, cfg.hidden_size}, 2)),
                 std::invalid_argument);
}

TEST(ModelErrorTest, HiddenSizeMismatch) {
    auto cfg = tiny_config();
    cfg.hidden_size = 15;  // not Hq * D
    EXPECT_THROW(make_model<float>(cfg, 0), std::invalid_argument);
}

TEST(TransformerBlockErrorTest, PositionIdsShape) {
    const auto cfg = tiny_config();
    const auto w = make_block_weights<float>(cfg, 0);
    auto x = rand_weight<float>({1, 3, cfg.hidden_size}, 0);
    auto pos = Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda);
    EXPECT_THROW(transformer_block(x, pos, w, cfg), std::invalid_argument);
}
