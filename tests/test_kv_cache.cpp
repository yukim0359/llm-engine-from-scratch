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
            return {1e-2, 2e-2};
        default:
            throw std::invalid_argument("unsupported dtype");
    }
}

}  // namespace

template <typename T>
class KVCacheTest : public ::testing::Test {};

using KVCacheTypes = ::testing::Types<float, __nv_bfloat16>;
TYPED_TEST_SUITE(KVCacheTest, KVCacheTypes);

TYPED_TEST(KVCacheTest, QkNormPrefillEquivalence) {
    auto cfg = tiny_config(/*layers=*/2);
    cfg.qk_norm = true;
    cfg.hidden_size = 12;
    Model model = make_model<TypeParam>(cfg, /*seed=*/4);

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
        .eos_token_ids = std::vector<int32_t>{},
        .use_kv_cache = true,
    };
    GenerationConfig without_cache{
        .max_new_tokens = 5,
        .eos_token_ids = std::vector<int32_t>{},
        .use_kv_cache = false,
    };
    GenerationConfig with_graph{
        .max_new_tokens = 5,
        .eos_token_ids = std::vector<int32_t>{},
        .use_kv_cache = true,
        .use_cuda_graph = true,
    };

    EXPECT_EQ(generate_greedy(model, prompt, with_cache),
              generate_greedy(model, prompt, without_cache));
    EXPECT_EQ(generate_greedy(model, prompt, with_cache),
              generate_greedy(model, prompt, with_graph));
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

template <typename T>
void expect_batch_matches_rows(const Model& model, const ModelConfig& cfg, int64_t batch,
                               const std::vector<int32_t>& ids_host, int64_t capacity) {
    const int64_t S = static_cast<int64_t>(ids_host.size()) / batch;
    std::vector<int32_t> pos_host(ids_host.size());
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t s = 0; s < S; ++s) {
            pos_host[static_cast<size_t>(b * S + s)] = static_cast<int32_t>(s);
        }
    }

    auto cache = model.make_kv_cache(capacity, batch);
    auto batched = model.forward(Tensor::from_host({batch, S}, ids_host, Device::Cuda),
                                 Tensor::from_host({batch, S}, pos_host, Device::Cuda), &cache,
                                 /*last_token_only=*/true);
    ASSERT_GT(capacity, S);
    EXPECT_EQ(cache.batch_size(), batch);
    EXPECT_EQ(cache.length(), S);

    const int64_t V = cfg.vocab_size;
    const auto batched_host = batched.template to_host<T>();
    for (int64_t b = 0; b < batch; ++b) {
        std::vector<int32_t> row_ids(ids_host.begin() + b * S, ids_host.begin() + (b + 1) * S);
        std::vector<int32_t> row_pos(static_cast<size_t>(S));
        for (int64_t s = 0; s < S; ++s) {
            row_pos[static_cast<size_t>(s)] = static_cast<int32_t>(s);
        }
        auto row_cache = model.make_kv_cache(capacity, 1);
        auto row = model.forward(Tensor::from_host({1, S}, row_ids, Device::Cuda),
                                 Tensor::from_host({1, S}, row_pos, Device::Cuda), &row_cache,
                                 /*last_token_only=*/true);
        const auto row_host = row.template to_host<T>();
        for (int64_t v = 0; v < V; ++v) {
            const float expected = to_f32(row_host[static_cast<size_t>(v)]);
            const float actual = to_f32(batched_host[static_cast<size_t>(b * V + v)]);
            const auto tol = decode_vs_prefill_tolerances(DTypeTraits<T>::value);
            EXPECT_NEAR(actual, expected, tol.atol + tol.rtol * std::abs(expected))
                << "b=" << b << " v=" << v;
        }
    }
}

TYPED_TEST(KVCacheTest, BatchedPrefillEquivalence) {
    const auto cfg = tiny_config(/*layers=*/2);
    Model model = make_model<TypeParam>(cfg, /*seed=*/51);
    for (int64_t batch : {2, 4}) {
        std::vector<int32_t> ids;
        for (int64_t b = 0; b < batch; ++b) {
            ids.insert(ids.end(), {1, 2, 3, static_cast<int32_t>(4 + b)});
        }
        expect_batch_matches_rows<TypeParam>(model, cfg, batch, ids, /*capacity=*/8);
    }
}

TYPED_TEST(KVCacheTest, BatchedDecodeEquivalence) {
    const auto cfg = tiny_config(/*layers=*/2);
    Model model = make_model<TypeParam>(cfg, /*seed=*/61);
    constexpr int64_t B = 2;
    constexpr int64_t capacity = 8;
    const std::vector<std::vector<int32_t>> rows = {{1, 2, 3, 4}, {5, 6, 7, 8}};

    auto cache = model.make_kv_cache(capacity, B);
    for (int64_t s = 0; s < 4; ++s) {
        std::vector<int32_t> ids = {rows[0][static_cast<size_t>(s)],
                                    rows[1][static_cast<size_t>(s)]};
        std::vector<int32_t> pos = {static_cast<int32_t>(s), static_cast<int32_t>(s)};
        auto step = model.forward(Tensor::from_host({B, 1}, ids, Device::Cuda),
                                  Tensor::from_host({B, 1}, pos, Device::Cuda), &cache,
                                  /*last_token_only=*/true);
        const auto step_host = step.template to_host<TypeParam>();

        for (int64_t b = 0; b < B; ++b) {
            std::vector<int32_t> prefix(rows[static_cast<size_t>(b)].begin(),
                                        rows[static_cast<size_t>(b)].begin() + s + 1);
            std::vector<int32_t> positions(prefix.size());
            for (size_t p = 0; p < positions.size(); ++p) {
                positions[p] = static_cast<int32_t>(p);
            }
            auto full = model.forward(
                Tensor::from_host({1, static_cast<int64_t>(prefix.size())}, prefix, Device::Cuda),
                Tensor::from_host({1, static_cast<int64_t>(prefix.size())}, positions,
                                  Device::Cuda),
                nullptr, /*last_token_only=*/true);
            const auto full_host = full.template to_host<TypeParam>();
            const auto tol = decode_vs_prefill_tolerances(DTypeTraits<TypeParam>::value);
            for (int64_t v = 0; v < cfg.vocab_size; ++v) {
                const float expected = to_f32(full_host[static_cast<size_t>(v)]);
                const float actual = to_f32(step_host[static_cast<size_t>(b * cfg.vocab_size + v)]);
                EXPECT_NEAR(actual, expected, tol.atol + tol.rtol * std::abs(expected));
            }
        }
    }
    EXPECT_EQ(cache.length(), 4);
}

TEST(KVCacheTest, DecodeAppendUsesPosition) {
    LayerKVCache layer;
    constexpr int64_t B = 2;
    constexpr int64_t capacity = 8;
    constexpr int64_t Hkv = 2;
    constexpr int64_t D = 4;
    layer.key = Tensor({B, capacity, Hkv, D}, DType::FP32, Device::Cuda);
    layer.value = Tensor({B, capacity, Hkv, D}, DType::FP32, Device::Cuda);

    const auto k = random_vector<float>(static_cast<size_t>(B * Hkv * D), 7);
    const auto v = random_vector<float>(static_cast<size_t>(B * Hkv * D), 8);
    const std::vector<int32_t> positions = {1, 6};
    append_decode_kv_cache(layer, Tensor::from_host({B, 1, Hkv, D}, k, Device::Cuda),
                           Tensor::from_host({B, 1, Hkv, D}, v, Device::Cuda),
                           Tensor::from_host({B, 1}, positions, Device::Cuda));

    const auto key = layer.key.to_host<float>();
    const auto value = layer.value.to_host<float>();
    const size_t row = static_cast<size_t>(Hkv * D);
    for (int64_t b = 0; b < B; ++b) {
        const size_t dst = (static_cast<size_t>(b) * static_cast<size_t>(capacity) +
                            static_cast<size_t>(positions[static_cast<size_t>(b)])) *
                           row;
        EXPECT_EQ(std::vector<float>(key.begin() + static_cast<std::ptrdiff_t>(dst),
                                     key.begin() + static_cast<std::ptrdiff_t>(dst + row)),
                  std::vector<float>(k.begin() + static_cast<std::ptrdiff_t>(b * row),
                                     k.begin() + static_cast<std::ptrdiff_t>((b + 1) * row)));
        EXPECT_EQ(std::vector<float>(value.begin() + static_cast<std::ptrdiff_t>(dst),
                                     value.begin() + static_cast<std::ptrdiff_t>(dst + row)),
                  std::vector<float>(v.begin() + static_cast<std::ptrdiff_t>(b * row),
                                     v.begin() + static_cast<std::ptrdiff_t>((b + 1) * row)));
    }
}

TEST(KVCacheTest, NoncontiguousAppend) {
    LayerKVCache layer;
    constexpr int64_t B = 2;
    constexpr int64_t capacity = 8;
    constexpr int64_t Hkv = 2;
    constexpr int64_t D = 4;
    layer.key = Tensor({B, capacity, Hkv, D}, DType::FP32, Device::Cuda);
    layer.value = Tensor({B, capacity, Hkv, D}, DType::FP32, Device::Cuda);

    const auto k0 = random_vector<float>(static_cast<size_t>(B * 3 * Hkv * D), 3);
    const auto v0 = random_vector<float>(static_cast<size_t>(B * 3 * Hkv * D), 4);
    append_kv_cache(layer, Tensor::from_host({B, 3, Hkv, D}, k0, Device::Cuda),
                    Tensor::from_host({B, 3, Hkv, D}, v0, Device::Cuda), 0);

    const auto k1 = random_vector<float>(static_cast<size_t>(B * 1 * Hkv * D), 5);
    const auto v1 = random_vector<float>(static_cast<size_t>(B * 1 * Hkv * D), 6);
    append_kv_cache(layer, Tensor::from_host({B, 1, Hkv, D}, k1, Device::Cuda),
                    Tensor::from_host({B, 1, Hkv, D}, v1, Device::Cuda), 3);

    const auto key = layer.key.narrow(1, 0, 4).contiguous().to_host<float>();
    ASSERT_EQ(key.size(), static_cast<size_t>(B * 4 * Hkv * D));
    for (int64_t b = 0; b < B; ++b) {
        const size_t prefix = static_cast<size_t>(b * 3 * Hkv * D);
        const size_t dst = static_cast<size_t>(b * 4 * Hkv * D);
        EXPECT_EQ(
            std::vector<float>(key.begin() + static_cast<std::ptrdiff_t>(dst),
                               key.begin() + static_cast<std::ptrdiff_t>(dst + 3 * Hkv * D)),
            std::vector<float>(k0.begin() + static_cast<std::ptrdiff_t>(prefix),
                               k0.begin() + static_cast<std::ptrdiff_t>(prefix + 3 * Hkv * D)));
        const size_t tail = dst + static_cast<size_t>(3 * Hkv * D);
        EXPECT_EQ(std::vector<float>(key.begin() + static_cast<std::ptrdiff_t>(tail),
                                     key.begin() + static_cast<std::ptrdiff_t>(tail + Hkv * D)),
                  std::vector<float>(k1.begin() + static_cast<std::ptrdiff_t>(b * Hkv * D),
                                     k1.begin() + static_cast<std::ptrdiff_t>((b + 1) * Hkv * D)));
    }
}

TEST(KVCacheErrorTest, BatchMismatch) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/71);
    auto cache = model.make_kv_cache(8, 2);
    EXPECT_THROW(
        model.forward(Tensor::from_host({1, 2}, std::vector<int32_t>{1, 2}, Device::Cuda),
                      Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda), &cache),
        std::invalid_argument);
}

TEST(KVCacheErrorTest, BatchedOverflow) {
    auto cfg = tiny_config(/*layers=*/1);
    cfg.max_position_embeddings = 4;
    Model model = make_model<float>(cfg, /*seed=*/73);
    auto cache = model.make_kv_cache(3, 2);
    model.forward(Tensor::from_host({2, 2}, std::vector<int32_t>{1, 2, 3, 4}, Device::Cuda),
                  Tensor::from_host({2, 2}, std::vector<int32_t>{0, 1, 0, 1}, Device::Cuda),
                  &cache);
    EXPECT_THROW(
        model.forward(Tensor::from_host({2, 2}, std::vector<int32_t>{5, 6, 7, 8}, Device::Cuda),
                      Tensor::from_host({2, 2}, std::vector<int32_t>{2, 3, 2, 3}, Device::Cuda),
                      &cache),
        std::invalid_argument);
}

TYPED_TEST(KVCacheTest, BatchedReset) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<TypeParam>(cfg, /*seed=*/75);
    auto cache = model.make_kv_cache(8, 2);
    auto ids = Tensor::from_host({2, 2}, std::vector<int32_t>{1, 2, 3, 4}, Device::Cuda);
    auto pos = Tensor::from_host({2, 2}, std::vector<int32_t>{0, 1, 0, 1}, Device::Cuda);
    model.forward(ids, pos, &cache);
    cache.reset();
    EXPECT_EQ(cache.length(), 0);
    EXPECT_EQ(cache.batch_size(), 2);
    auto reused = model.forward(ids, pos, &cache, /*last_token_only=*/true);
    auto fresh_cache = model.make_kv_cache(8, 2);
    auto fresh = model.forward(ids, pos, &fresh_cache, /*last_token_only=*/true);
    expect_logits_near<TypeParam>(reused, fresh);
}

TEST(KVCacheErrorTest, KVCacheCapacityOverflow) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/43);

    EXPECT_THROW(model.make_kv_cache(0), std::invalid_argument);
    EXPECT_THROW(model.make_kv_cache(-1), std::invalid_argument);
    EXPECT_THROW(model.make_kv_cache(cfg.max_position_embeddings + 1), std::invalid_argument);
    EXPECT_THROW(model.make_kv_cache(4, 0), std::invalid_argument);
    EXPECT_THROW(model.make_kv_cache(4, -1), std::invalid_argument);
}
