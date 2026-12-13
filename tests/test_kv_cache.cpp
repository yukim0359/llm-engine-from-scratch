#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "llm/model/model.hpp"
#include "llm/runtime/generation.hpp"
#include "test_model_utils.hpp"
#include "test_utils.hpp"

namespace {

template <typename T>
void expect_logits_near(const Tensor& actual, const Tensor& expected, Tolerance tol) {
    ASSERT_EQ(actual.shape(), expected.shape());
    ASSERT_EQ(actual.dtype(), expected.dtype());

    const auto a = actual.template to_host<T>();
    const auto e = expected.template to_host<T>();
    ASSERT_EQ(a.size(), e.size());

    for (size_t i = 0; i < a.size(); ++i) {
        const float ref = to_f32(e[i]);
        EXPECT_NEAR(to_f32(a[i]), ref, tol.atol + tol.rtol * std::abs(ref)) << "index = " << i;
    }
}

template <typename T>
void expect_logits_near(const Tensor& actual, const Tensor& expected) {
    expect_logits_near<T>(actual, expected, tolerances(DTypeTraits<T>::value));
}

// Decode uses fused attention (FP32 scores/softmax); prefill uses generic attention
// (BF16 intermediates). Do not require bit-match with the unfused BF16 path.
Tolerance decode_vs_prefill_tolerances(DType dtype) {
    switch (dtype) {
        case DType::FP32:
            return {1e-5, 1e-4};
        case DType::FP16:
            return {5e-4, 2e-3};
        case DType::BF16:
            return {4e-3, 2e-2};
        default:
            throw std::invalid_argument("unsupported dtype");
    }
}

}  // namespace

template <typename T>
class KVCacheTest : public ::testing::Test {};

using KVCacheTypes = ::testing::Types<float, __nv_bfloat16>;
TYPED_TEST_SUITE(KVCacheTest, KVCacheTypes);

TYPED_TEST(KVCacheTest, PrefillEquivalence) {
    const auto cfg = tiny_config(/*layers=*/2);
    Model model = make_model<TypeParam>(cfg, /*seed=*/3);

    const std::vector<int32_t> ids_host = {1, 2, 3, 4};
    const std::vector<int32_t> pos_host = {0, 1, 2, 3};
    auto ids = Tensor::from_host({1, 4}, ids_host, Device::Cuda);
    auto pos = Tensor::from_host({1, 4}, pos_host, Device::Cuda);

    auto baseline = model.forward(ids, pos);

    auto cache = model.make_kv_cache(cfg.max_position_embeddings);
    auto cached = model.forward(ids, pos, &cache);

    EXPECT_EQ(cache.length(), 4);
    expect_logits_near<TypeParam>(cached, baseline);
}

TYPED_TEST(KVCacheTest, DecodeEquivalence) {
    const auto cfg = tiny_config(/*layers=*/2);
    Model model = make_model<TypeParam>(cfg, /*seed=*/9);

    const std::vector<int32_t> tokens = {7, 11, 13, 17};
    auto cache = model.make_kv_cache(cfg.max_position_embeddings);

    for (size_t i = 0; i < tokens.size(); ++i) {
        const int64_t past_len = cache.length();
        ASSERT_EQ(past_len, static_cast<int64_t>(i));

        auto step_ids = Tensor::from_host({1, 1}, std::vector<int32_t>{tokens[i]}, Device::Cuda);
        auto step_pos =
            Tensor::from_host({1, 1}, std::vector<int32_t>{static_cast<int32_t>(i)}, Device::Cuda);
        auto step_logits = model.forward(step_ids, step_pos, &cache);

        std::vector<int32_t> prefix(tokens.begin(),
                                    tokens.begin() + static_cast<std::ptrdiff_t>(i) + 1);
        std::vector<int32_t> positions(prefix.size());
        for (size_t p = 0; p < positions.size(); ++p) {
            positions[p] = static_cast<int32_t>(p);
        }
        auto full_ids =
            Tensor::from_host({1, static_cast<int64_t>(prefix.size())}, prefix, Device::Cuda);
        auto full_pos =
            Tensor::from_host({1, static_cast<int64_t>(prefix.size())}, positions, Device::Cuda);
        auto full_logits = model.forward(full_ids, full_pos);

        const int64_t V = cfg.vocab_size;
        auto step_last = step_logits.view({V});
        auto full_last = full_logits.narrow(1, static_cast<int64_t>(i), 1).view({V});
        expect_logits_near<TypeParam>(step_last, full_last,
                                      decode_vs_prefill_tolerances(DTypeTraits<TypeParam>::value));
    }

    EXPECT_EQ(cache.length(), static_cast<int64_t>(tokens.size()));
}

TYPED_TEST(KVCacheTest, ChunkedPrefill) {
    const auto cfg = tiny_config(/*layers=*/2);
    Model model = make_model<TypeParam>(cfg, /*seed=*/12);

    const std::vector<int32_t> ids_host = {1, 2, 3, 4, 5, 6};
    const std::vector<int32_t> pos_host = {0, 1, 2, 3, 4, 5};
    auto full_ids = Tensor::from_host({1, 6}, ids_host, Device::Cuda);
    auto full_pos = Tensor::from_host({1, 6}, pos_host, Device::Cuda);
    auto baseline = model.forward(full_ids, full_pos);

    auto cache = model.make_kv_cache(cfg.max_position_embeddings);
    auto chunk0 =
        model.forward(Tensor::from_host({1, 2}, std::vector<int32_t>{1, 2}, Device::Cuda),
                      Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda), &cache);
    auto chunk1 =
        model.forward(Tensor::from_host({1, 2}, std::vector<int32_t>{3, 4}, Device::Cuda),
                      Tensor::from_host({1, 2}, std::vector<int32_t>{2, 3}, Device::Cuda), &cache);
    auto chunk2 =
        model.forward(Tensor::from_host({1, 2}, std::vector<int32_t>{5, 6}, Device::Cuda),
                      Tensor::from_host({1, 2}, std::vector<int32_t>{4, 5}, Device::Cuda), &cache);

    EXPECT_EQ(cache.length(), 6);
    expect_logits_near<TypeParam>(chunk0, baseline.narrow(1, 0, 2));
    expect_logits_near<TypeParam>(chunk1, baseline.narrow(1, 2, 2));
    expect_logits_near<TypeParam>(chunk2, baseline.narrow(1, 4, 2));
}

TYPED_TEST(KVCacheTest, CacheLength) {
    const auto cfg = tiny_config(/*layers=*/2);
    Model model = make_model<TypeParam>(cfg, /*seed=*/15);
    auto cache = model.make_kv_cache(cfg.max_position_embeddings);

    EXPECT_EQ(cache.length(), 0);
    EXPECT_EQ(cache.capacity(), cfg.max_position_embeddings);

    model.forward(Tensor::from_host({1, 3}, std::vector<int32_t>{1, 2, 3}, Device::Cuda),
                  Tensor::from_host({1, 3}, std::vector<int32_t>{0, 1, 2}, Device::Cuda), &cache);
    EXPECT_EQ(cache.length(), 3);

    model.forward(Tensor::from_host({1, 1}, std::vector<int32_t>{4}, Device::Cuda),
                  Tensor::from_host({1, 1}, std::vector<int32_t>{3}, Device::Cuda), &cache);
    EXPECT_EQ(cache.length(), 4);
}

TEST(KVCacheErrorTest, CacheOverflow) {
    auto cfg = tiny_config(/*layers=*/1);
    cfg.max_position_embeddings = 3;
    Model model = make_model<float>(cfg, /*seed=*/21);
    auto cache = model.make_kv_cache(cfg.max_position_embeddings);

    model.forward(Tensor::from_host({1, 2}, std::vector<int32_t>{1, 2}, Device::Cuda),
                  Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda), &cache);

    EXPECT_THROW(
        model.forward(Tensor::from_host({1, 2}, std::vector<int32_t>{3, 4}, Device::Cuda),
                      Tensor::from_host({1, 2}, std::vector<int32_t>{2, 3}, Device::Cuda), &cache),
        std::invalid_argument);
}

TYPED_TEST(KVCacheTest, Reset) {
    const auto cfg = tiny_config(/*layers=*/2);
    Model model = make_model<TypeParam>(cfg, /*seed=*/27);

    auto cache = model.make_kv_cache(cfg.max_position_embeddings);
    model.forward(Tensor::from_host({1, 3}, std::vector<int32_t>{1, 2, 3}, Device::Cuda),
                  Tensor::from_host({1, 3}, std::vector<int32_t>{0, 1, 2}, Device::Cuda), &cache);
    ASSERT_EQ(cache.length(), 3);

    cache.reset();
    EXPECT_EQ(cache.length(), 0);

    auto ids = Tensor::from_host({1, 2}, std::vector<int32_t>{8, 9}, Device::Cuda);
    auto pos = Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda);
    auto reused = model.forward(ids, pos, &cache);
    auto fresh_cache = model.make_kv_cache(cfg.max_position_embeddings);
    auto fresh = model.forward(ids, pos, &fresh_cache);

    EXPECT_EQ(cache.length(), 2);
    expect_logits_near<TypeParam>(reused, fresh);
}

TEST(KVCacheTest, GenerationEquivalence) {
    const auto cfg = tiny_config(/*layers=*/2);
    Model model = make_model<float>(cfg, /*seed=*/33);

    const std::vector<int32_t> prompt = {1, 2, 3};
    GenerationConfig with_cache{
        .max_new_tokens = 5,
        .eos_token_id = -1,
        .use_kv_cache = true,
    };
    GenerationConfig without_cache{
        .max_new_tokens = 5,
        .eos_token_id = -1,
        .use_kv_cache = false,
    };

    EXPECT_EQ(generate_greedy(model, prompt, with_cache),
              generate_greedy(model, prompt, without_cache));
}

TEST(KVCacheTest, CustomKVCacheCapacity) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/41);

    auto cache = model.make_kv_cache(8);
    EXPECT_EQ(cache.capacity(), 8);

    model.forward(Tensor::from_host({1, 3}, std::vector<int32_t>{1, 2, 3}, Device::Cuda),
                  Tensor::from_host({1, 3}, std::vector<int32_t>{0, 1, 2}, Device::Cuda), &cache);
    EXPECT_EQ(cache.length(), 3);
}

TEST(KVCacheErrorTest, KVCacheCapacityOverflow) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/43);

    EXPECT_THROW(model.make_kv_cache(0), std::invalid_argument);
    EXPECT_THROW(model.make_kv_cache(-1), std::invalid_argument);
    EXPECT_THROW(model.make_kv_cache(cfg.max_position_embeddings + 1), std::invalid_argument);
}
