#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "llm/model/model.hpp"
#include "test_model_utils.hpp"
#include "test_utils.hpp"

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

TYPED_TEST(ModelTest, LastTokenOnly) {
    const auto cfg = tiny_config(/*layers=*/2);
    Model model = make_model<TypeParam>(cfg, 5);

    constexpr int64_t S = 4;
    auto ids = Tensor::from_host({1, S}, std::vector<int32_t>{1, 2, 3, 4}, Device::Cuda);
    auto pos = Tensor::from_host({1, S}, std::vector<int32_t>{0, 1, 2, 3}, Device::Cuda);

    auto full = model.forward(ids, pos);
    auto last = model.forward(ids, pos, /*cache=*/nullptr, /*last_token_only=*/true);

    EXPECT_EQ(last.shape(), (std::vector<int64_t>{1, 1, cfg.vocab_size}));

    const auto full_host = full.template to_host<TypeParam>();
    const auto last_host = last.template to_host<TypeParam>();
    const auto [atol, rtol] = tolerances(DTypeTraits<TypeParam>::value);
    const size_t V = static_cast<size_t>(cfg.vocab_size);
    ASSERT_EQ(last_host.size(), V);

    for (size_t i = 0; i < V; ++i) {
        const float expected = to_f32(full_host[static_cast<size_t>(S - 1) * V + i]);
        EXPECT_NEAR(to_f32(last_host[i]), expected, atol + rtol * std::abs(expected))
            << "vocab index = " << i;
    }
}

TYPED_TEST(ModelTest, BatchedLastTokenOnly) {
    const auto cfg = tiny_config(/*layers=*/2);
    Model model = make_model<TypeParam>(cfg, 8);

    constexpr int64_t B = 3;
    constexpr int64_t S = 4;
    const std::vector<int32_t> ids_host = {1, 2, 3, 4, 5, 6, 7, 8, 2, 4, 6, 8};
    const std::vector<int32_t> pos_host = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    auto ids = Tensor::from_host({B, S}, ids_host, Device::Cuda);
    auto pos = Tensor::from_host({B, S}, pos_host, Device::Cuda);

    auto full = model.forward(ids, pos);
    auto last = model.forward(ids, pos, nullptr, /*last_token_only=*/true);
    EXPECT_EQ(last.shape(), (std::vector<int64_t>{B, 1, cfg.vocab_size}));

    const auto full_host = full.template to_host<TypeParam>();
    const auto last_host = last.template to_host<TypeParam>();
    const auto [atol, rtol] = tolerances(DTypeTraits<TypeParam>::value);
    const size_t V = static_cast<size_t>(cfg.vocab_size);
    for (int64_t b = 0; b < B; ++b) {
        for (size_t i = 0; i < V; ++i) {
            const float expected = to_f32(full_host[static_cast<size_t>(b * S + (S - 1)) * V + i]);
            EXPECT_NEAR(to_f32(last_host[static_cast<size_t>(b) * V + i]), expected,
                        atol + rtol * std::abs(expected));
        }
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

TEST(ModelErrorTest, HiddenSizeIndependentOfHeadDim) {
    auto cfg = tiny_config(/*layers=*/1);
    cfg.hidden_size = 12;  // Hq * D == 16
    cfg.qk_norm = true;
    Model model = make_model<float>(cfg, 0);

    auto ids = Tensor::from_host({1, 2}, std::vector<int32_t>{1, 2}, Device::Cuda);
    auto pos = Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda);
    Tensor logits = model.forward(ids, pos);
    EXPECT_EQ(logits.shape(), (std::vector<int64_t>{1, 2, cfg.vocab_size}));
    for (const float v : logits.to_host<float>()) {
        EXPECT_TRUE(std::isfinite(v));
    }
}

TEST(ModelErrorTest, BlockWeightShapeMismatch) {
    auto cfg = tiny_config(/*layers=*/1);
    auto w = make_block_weights<float>(cfg, 0);
    w.attention.qkv_proj = rand_weight<float>({cfg.hidden_size, cfg.hidden_size + 1}, 99);
    EXPECT_THROW(Model(cfg, rand_weight<float>({cfg.vocab_size, cfg.hidden_size}, 0),
                       std::vector<TransformerBlockWeights>{std::move(w)},
                       rand_weight<float>({cfg.hidden_size}, 1),
                       rand_weight<float>({cfg.vocab_size, cfg.hidden_size}, 2)),
                 std::invalid_argument);
}

TEST(TransformerBlockErrorTest, PositionIdsShape) {
    const auto cfg = tiny_config();
    const auto w = make_block_weights<float>(cfg, 0);
    auto x = rand_weight<float>({1, 3, cfg.hidden_size}, 0);
    auto pos = Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda);
    EXPECT_THROW(transformer_block(x, pos, w, cfg), std::invalid_argument);
}
