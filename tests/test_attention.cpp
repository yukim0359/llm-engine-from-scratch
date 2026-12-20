#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

// Initial attention-only tolerances (not a guaranteed error bound). Shared tolerances() unchanged.
Tolerance attention_tolerances(DType dtype) {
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

template <typename T>
std::vector<double> cpu_attention(const std::vector<T>& q, const std::vector<T>& k,
                                  const std::vector<T>& v, int64_t B, int64_t Sq, int64_t Sk,
                                  int64_t Hq, int64_t Hkv, int64_t D, bool causal) {
    const int64_t G = Hq / Hkv;
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    const int64_t query_start = causal ? (Sk - Sq) : 0;

    std::vector<double> out(static_cast<size_t>(B * Sq * Hq * D), 0.0);
    std::vector<double> scores(static_cast<size_t>(Sq * Sk));

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t hq = 0; hq < Hq; ++hq) {
            const int64_t hkv = hq / G;
            for (int64_t sq = 0; sq < Sq; ++sq) {
                double max_val = -std::numeric_limits<double>::infinity();
                for (int64_t sk = 0; sk < Sk; ++sk) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < D; ++d) {
                        const size_t qi = static_cast<size_t>(((b * Sq + sq) * Hq + hq) * D + d);
                        const size_t ki = static_cast<size_t>(((b * Sk + sk) * Hkv + hkv) * D + d);
                        dot +=
                            static_cast<double>(to_f32(q[qi])) * static_cast<double>(to_f32(k[ki]));
                    }
                    double s = scale * dot;
                    if (causal && sk > query_start + sq) {
                        s = -std::numeric_limits<double>::infinity();
                    }
                    scores[static_cast<size_t>(sq * Sk + sk)] = s;
                    max_val = std::max(max_val, s);
                }

                double sum = 0.0;
                for (int64_t sk = 0; sk < Sk; ++sk) {
                    const double e = std::exp(scores[static_cast<size_t>(sq * Sk + sk)] - max_val);
                    scores[static_cast<size_t>(sq * Sk + sk)] = e;
                    sum += e;
                }
                for (int64_t sk = 0; sk < Sk; ++sk) {
                    scores[static_cast<size_t>(sq * Sk + sk)] /= sum;
                }

                for (int64_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int64_t sk = 0; sk < Sk; ++sk) {
                        const size_t vi = static_cast<size_t>(((b * Sk + sk) * Hkv + hkv) * D + d);
                        acc += scores[static_cast<size_t>(sq * Sk + sk)] *
                               static_cast<double>(to_f32(v[vi]));
                    }
                    out[static_cast<size_t>(((b * Sq + sq) * Hq + hq) * D + d)] = acc;
                }
            }
        }
    }
    return out;
}

template <typename T>
void run_case(int64_t B, int64_t Sq, int64_t Sk, int64_t Hq, int64_t Hkv, int64_t D,
              bool causal = true, uint32_t seed = 0) {
    SCOPED_TRACE(B);
    SCOPED_TRACE(Sq);
    SCOPED_TRACE(Sk);
    SCOPED_TRACE(Hq);
    SCOPED_TRACE(Hkv);
    SCOPED_TRACE(D);
    SCOPED_TRACE(causal);

    ASSERT_GT(Hkv, 0);
    ASSERT_EQ(Hq % Hkv, 0);
    ASSERT_GT(D, 0);
    ASSERT_GT(Sk, 0);

    const auto q_host = random_vector<T>(static_cast<size_t>(B * Sq * Hq * D), seed);
    const auto k_host = random_vector<T>(static_cast<size_t>(B * Sk * Hkv * D), seed + 1);
    const auto v_host = random_vector<T>(static_cast<size_t>(B * Sk * Hkv * D), seed + 2);
    const auto expected = cpu_attention(q_host, k_host, v_host, B, Sq, Sk, Hq, Hkv, D, causal);

    Tensor q = Tensor::from_host({B, Sq, Hq, D}, q_host, Device::Cuda);
    Tensor k = Tensor::from_host({B, Sk, Hkv, D}, k_host, Device::Cuda);
    Tensor v = Tensor::from_host({B, Sk, Hkv, D}, v_host, Device::Cuda);
    Tensor out = attention(q, k, v, causal);

    EXPECT_EQ(out.shape(), (std::vector<int64_t>{B, Sq, Hq, D}));
    EXPECT_EQ(out.dtype(), DTypeTraits<T>::value);
    EXPECT_EQ(out.device(), Device::Cuda);
    expect_near_vec(out.template to_host<T>(), expected,
                    attention_tolerances(DTypeTraits<T>::value));
}

}  // namespace

template <typename T>
class AttentionTest : public ::testing::Test {};

using AttentionTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(AttentionTest, AttentionTypes);

TYPED_TEST(AttentionTest, MHA) {
    run_case<TypeParam>(2, 8, 8, 4, 4, 16);
}

TYPED_TEST(AttentionTest, GQA) {
    run_case<TypeParam>(2, 8, 8, 8, 2, 16);
}

TYPED_TEST(AttentionTest, MQA) {
    run_case<TypeParam>(1, 8, 8, 8, 1, 16);
}

TYPED_TEST(AttentionTest, Decode) {
    run_case<TypeParam>(1, 1, 128, 8, 2, 32);
}

TYPED_TEST(AttentionTest, ChunkedPrefill) {
    run_case<TypeParam>(1, 4, 12, 8, 2, 16);
}

TYPED_TEST(AttentionTest, NonCausal) {
    run_case<TypeParam>(1, 4, 8, 4, 4, 16, /*causal=*/false);
}

TYPED_TEST(AttentionTest, SingleToken) {
    run_case<TypeParam>(1, 1, 1, 4, 2, 8);
}

TYPED_TEST(AttentionTest, EmptyQuery) {
    run_case<TypeParam>(2, 0, 8, 4, 2, 16);
}

TEST(CausalMaskTest, PrefillMask) {
    // scores [1,1,4,4]; query_start=0 -> strict upper triangle = -inf
    std::vector<float> host(16, 1.f);
    Tensor scores = Tensor::from_host({1, 1, 4, 4}, host, Device::Cuda);
    causal_mask_(scores, 0);
    const auto out = scores.to_host<float>();
    for (int64_t q = 0; q < 4; ++q) {
        for (int64_t k = 0; k < 4; ++k) {
            const float v = out[static_cast<size_t>(q * 4 + k)];
            if (k > q) {
                EXPECT_TRUE(std::isinf(v) && v < 0.f) << "q=" << q << " k=" << k;
            } else {
                EXPECT_EQ(v, 1.f) << "q=" << q << " k=" << k;
            }
        }
    }
}

TEST(CausalMaskTest, ChunkedQueryStart) {
    // Sq=2, Sk=4, query_start=2 -> mask k > 2+q
    std::vector<float> host(8, 0.5f);
    Tensor scores = Tensor::from_host({1, 1, 2, 4}, host, Device::Cuda);
    causal_mask_(scores, 2);
    const auto out = scores.to_host<float>();
    EXPECT_EQ(out[0], 0.5f);  // q=0,k=0
    EXPECT_EQ(out[1], 0.5f);  // q=0,k=1
    EXPECT_EQ(out[2], 0.5f);  // q=0,k=2
    EXPECT_TRUE(std::isinf(out[3]) && out[3] < 0.f);
    EXPECT_EQ(out[4], 0.5f);  // q=1,k=0
    EXPECT_EQ(out[5], 0.5f);
    EXPECT_EQ(out[6], 0.5f);
    EXPECT_EQ(out[7], 0.5f);  // q=1,k=3 allowed
}

TEST(CausalMaskErrorTest, QueryStartOutOfRange) {
    Tensor scores({1, 1, 4, 4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(causal_mask_(scores, -1), std::invalid_argument);
    EXPECT_THROW(causal_mask_(scores, 1), std::invalid_argument);  // Sk-Sq=0
}

TEST(AttentionErrorTest, HeadCountNotDivisible) {
    Tensor q({1, 4, 6, 8}, DType::FP32, Device::Cuda);
    Tensor k({1, 4, 4, 8}, DType::FP32, Device::Cuda);
    Tensor v({1, 4, 4, 8}, DType::FP32, Device::Cuda);
    EXPECT_THROW(attention(q, k, v), std::invalid_argument);
}

TEST(AttentionErrorTest, CausalSqExceedsSk) {
    Tensor q({1, 8, 4, 8}, DType::FP32, Device::Cuda);
    Tensor k({1, 4, 4, 8}, DType::FP32, Device::Cuda);
    Tensor v({1, 4, 4, 8}, DType::FP32, Device::Cuda);
    EXPECT_THROW(attention(q, k, v, true), std::invalid_argument);
}

TEST(AttentionErrorTest, KVShapeMismatch) {
    Tensor q({1, 4, 4, 8}, DType::FP32, Device::Cuda);
    Tensor k({1, 4, 4, 8}, DType::FP32, Device::Cuda);
    Tensor v({1, 4, 2, 8}, DType::FP32, Device::Cuda);
    EXPECT_THROW(attention(q, k, v), std::invalid_argument);
}

TEST(AttentionErrorTest, ZeroSk) {
    Tensor q({1, 0, 4, 8}, DType::FP32, Device::Cuda);
    Tensor k({1, 0, 4, 8}, DType::FP32, Device::Cuda);
    Tensor v({1, 0, 4, 8}, DType::FP32, Device::Cuda);
    EXPECT_THROW(attention(q, k, v), std::invalid_argument);
}

template <typename T>
void run_decode_attention_case(int64_t Sk, int64_t Hq, int64_t Hkv, int64_t D, uint32_t seed = 0) {
    const int64_t B = 1;
    const int64_t Sq = 1;
    SCOPED_TRACE(Sk);
    SCOPED_TRACE(Hq);
    SCOPED_TRACE(Hkv);
    SCOPED_TRACE(D);

    const auto q_host = random_vector<T>(static_cast<size_t>(B * Sq * Hq * D), seed);
    const auto k_host = random_vector<T>(static_cast<size_t>(B * Sk * Hkv * D), seed + 1);
    const auto v_host = random_vector<T>(static_cast<size_t>(B * Sk * Hkv * D), seed + 2);
    const auto expected =
        cpu_attention(q_host, k_host, v_host, B, Sq, Sk, Hq, Hkv, D, /*causal=*/true);

    Tensor q = Tensor::from_host({B, Sq, Hq, D}, q_host, Device::Cuda);
    Tensor k = Tensor::from_host({B, Sk, Hkv, D}, k_host, Device::Cuda);
    Tensor v = Tensor::from_host({B, Sk, Hkv, D}, v_host, Device::Cuda);
    Tensor out = decode_attention(q, k, v);

    expect_near_vec(out.template to_host<T>(), expected,
                    attention_tolerances(DTypeTraits<T>::value));
}

TEST(DecodeAttentionTest, Shapes) {
    // Short: single-CTA path. Around 256/512: FlashDecoding split boundaries.
    // B=1, Hq=32, Hkv=8, D=128, BF16 follows the tuned Auto policy.
    const std::vector<int64_t> seq_lens = {1, 7, 8, 9, 128, 255, 256, 257, 512, 1024};

    for (int64_t Sk : seq_lens) {
        run_decode_attention_case<float>(Sk, 4, 4, 64, static_cast<uint32_t>(Sk));       // MHA D=64
        run_decode_attention_case<float>(Sk, 8, 2, 64, static_cast<uint32_t>(Sk + 17));  // GQA D=64
        run_decode_attention_case<float>(Sk, 8, 2, 128,
                                         static_cast<uint32_t>(Sk + 33));  // GQA D=128
        run_decode_attention_case<float>(Sk, 8, 1, 128,
                                         static_cast<uint32_t>(Sk + 51));  // MQA D=128
        run_decode_attention_case<__half>(Sk, 8, 2, 128, static_cast<uint32_t>(Sk + 71));
        // Long Mistral-shaped BF16 cases are expensive on CPU; keep boundaries only.
        if (Sk <= 512) {
            run_decode_attention_case<__nv_bfloat16>(Sk, 32, 8, 128,
                                                     static_cast<uint32_t>(Sk + 91));
        }
    }
}

template <typename T>
void run_strided_decode_case(int64_t B, int64_t Sk, int64_t Hq, int64_t Hkv, int64_t D,
                             uint32_t seed) {
    const int64_t capacity = Sk + 5;
    const int64_t Sq = 1;
    SCOPED_TRACE(B);
    SCOPED_TRACE(Sk);
    SCOPED_TRACE(D);

    const auto q_host = random_vector<T>(static_cast<size_t>(B * Sq * Hq * D), seed);
    const auto k_full = random_vector<T>(static_cast<size_t>(B * capacity * Hkv * D), seed + 1);
    const auto v_full = random_vector<T>(static_cast<size_t>(B * capacity * Hkv * D), seed + 2);

    std::vector<T> k_host(static_cast<size_t>(B * Sk * Hkv * D));
    std::vector<T> v_host(static_cast<size_t>(B * Sk * Hkv * D));
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < Sk; ++t) {
            const size_t src = static_cast<size_t>(((b * capacity + t) * Hkv) * D);
            const size_t dst = static_cast<size_t>(((b * Sk + t) * Hkv) * D);
            const size_t n = static_cast<size_t>(Hkv * D);
            std::copy_n(k_full.begin() + static_cast<std::ptrdiff_t>(src), n,
                        k_host.begin() + static_cast<std::ptrdiff_t>(dst));
            std::copy_n(v_full.begin() + static_cast<std::ptrdiff_t>(src), n,
                        v_host.begin() + static_cast<std::ptrdiff_t>(dst));
        }
    }
    const auto expected =
        cpu_attention(q_host, k_host, v_host, B, Sq, Sk, Hq, Hkv, D, /*causal=*/true);

    Tensor q = Tensor::from_host({B, Sq, Hq, D}, q_host, Device::Cuda);
    Tensor k = Tensor::from_host({B, capacity, Hkv, D}, k_full, Device::Cuda).narrow(1, 0, Sk);
    Tensor v = Tensor::from_host({B, capacity, Hkv, D}, v_full, Device::Cuda).narrow(1, 0, Sk);
    ASSERT_GT(k.stride(0), static_cast<size_t>(Sk * Hkv * D));
    if (B > 1) {
        ASSERT_FALSE(k.is_contiguous());
    }
    Tensor out = attention(q, k, v, /*causal=*/true);

    expect_near_vec(out.template to_host<T>(), expected,
                    attention_tolerances(DTypeTraits<T>::value));
}

TEST(DecodeAttentionTest, BatchedStridedKV) {
    const std::vector<int64_t> batches = {1, 2, 4, 8};
    const std::vector<int64_t> seq_lens = {1, 128, 255, 256, 257, 512, 1024};
    const std::vector<int64_t> head_dims = {64, 128};

    for (int64_t B : batches) {
        for (int64_t Sk : seq_lens) {
            for (int64_t D : head_dims) {
                run_strided_decode_case<float>(B, Sk, /*Hq=*/4, /*Hkv=*/2, D,
                                               static_cast<uint32_t>(B * 1000 + Sk + D));
            }
        }
    }
    run_strided_decode_case<__nv_bfloat16>(2, 257, /*Hq=*/4, /*Hkv=*/2, 128, 99);
}

template <typename T>
void run_dynamic_kv_length_case(int64_t capacity, int64_t Sk, int64_t Hq, int64_t Hkv, int64_t D,
                                uint32_t seed) {
    constexpr int64_t B = 1;
    constexpr int64_t Sq = 1;
    SCOPED_TRACE(capacity);
    SCOPED_TRACE(Sk);
    SCOPED_TRACE(D);

    const auto q_host = random_vector<T>(static_cast<size_t>(B * Sq * Hq * D), seed);
    const auto k_full = random_vector<T>(static_cast<size_t>(B * capacity * Hkv * D), seed + 1);
    const auto v_full = random_vector<T>(static_cast<size_t>(B * capacity * Hkv * D), seed + 2);
    const size_t prefix = static_cast<size_t>(Sk * Hkv * D);
    const auto expected = cpu_attention(
        q_host,
        std::vector<T>(k_full.begin(), k_full.begin() + static_cast<std::ptrdiff_t>(prefix)),
        std::vector<T>(v_full.begin(), v_full.begin() + static_cast<std::ptrdiff_t>(prefix)), B, Sq,
        Sk, Hq, Hkv, D, /*causal=*/true);

    Tensor q = Tensor::from_host({B, Sq, Hq, D}, q_host, Device::Cuda);
    Tensor k = Tensor::from_host({B, capacity, Hkv, D}, k_full, Device::Cuda);
    Tensor v = Tensor::from_host({B, capacity, Hkv, D}, v_full, Device::Cuda);
    Tensor pos =
        Tensor::from_host({B, 1}, std::vector<int32_t>{static_cast<int32_t>(Sk - 1)}, Device::Cuda);
    Tensor out = decode_attention(q, k, v, &pos);

    expect_near_vec(out.template to_host<T>(), expected,
                    attention_tolerances(DTypeTraits<T>::value));
}

TEST(DecodeAttentionTest, DynamicKVLength) {
    // Capacity fixes the split grid. Valid length is shorter, so later splits are empty.
    run_dynamic_kv_length_case<float>(300, 100, /*Hq=*/4, /*Hkv=*/2, 128, 11);
    run_dynamic_kv_length_case<float>(512, 257, /*Hq=*/4, /*Hkv=*/2, 128, 12);
    run_dynamic_kv_length_case<float>(32, 5, /*Hq=*/4, /*Hkv=*/2, 8, 13);
    run_dynamic_kv_length_case<__half>(300, 100, /*Hq=*/4, /*Hkv=*/2, 64, 14);
    run_dynamic_kv_length_case<float>(128, 40, /*Hq=*/4, /*Hkv=*/2, 256, 15);
    run_dynamic_kv_length_case<float>(512, 257, /*Hq=*/4, /*Hkv=*/2, 256, 16);
}

TEST(DecodeAttentionTest, EmptyKVLengthIsNaN) {
    auto check = [](int64_t capacity, int64_t D, int32_t position) {
        SCOPED_TRACE(capacity);
        SCOPED_TRACE(D);
        SCOPED_TRACE(position);
        constexpr int64_t B = 1;
        constexpr int64_t Sq = 1;
        constexpr int64_t Hq = 4;
        constexpr int64_t Hkv = 2;
        const size_t qn = static_cast<size_t>(Sq * Hq * D);
        const size_t kvn = static_cast<size_t>(capacity * Hkv * D);
        Tensor q = Tensor::from_host({B, Sq, Hq, D}, std::vector<float>(qn, 0.1f), Device::Cuda);
        Tensor k =
            Tensor::from_host({B, capacity, Hkv, D}, std::vector<float>(kvn, 0.2f), Device::Cuda);
        Tensor v =
            Tensor::from_host({B, capacity, Hkv, D}, std::vector<float>(kvn, 0.3f), Device::Cuda);
        Tensor pos = Tensor::from_host({B, 1}, std::vector<int32_t>{position}, Device::Cuda);
        Tensor out = decode_attention(q, k, v, &pos);
        for (float value : out.to_host<float>()) {
            EXPECT_TRUE(std::isnan(value));
        }
    };
    check(32, 64, -1);
    check(32, 64, 32);
    check(512, 128, -1);
    check(512, 128, 512);
    check(32, 8, -1);
    check(32, 8, 32);
    check(32, 256, -1);
    check(32, 256, 32);
    check(512, 256, -1);
    check(512, 256, 512);
}

template <typename T>
void run_flash_case(int64_t B, int64_t Sq, int64_t Sk, int64_t Hq, int64_t Hkv, int64_t D,
                    bool causal = true, uint32_t seed = 0) {
    SCOPED_TRACE(B);
    SCOPED_TRACE(Sq);
    SCOPED_TRACE(Sk);
    SCOPED_TRACE(Hq);
    SCOPED_TRACE(Hkv);
    SCOPED_TRACE(D);
    SCOPED_TRACE(causal);

    const auto q_host = random_vector<T>(static_cast<size_t>(B * Sq * Hq * D), seed);
    const auto k_host = random_vector<T>(static_cast<size_t>(B * Sk * Hkv * D), seed + 1);
    const auto v_host = random_vector<T>(static_cast<size_t>(B * Sk * Hkv * D), seed + 2);
    const auto expected = cpu_attention(q_host, k_host, v_host, B, Sq, Sk, Hq, Hkv, D, causal);

    Tensor q = Tensor::from_host({B, Sq, Hq, D}, q_host, Device::Cuda);
    Tensor k = Tensor::from_host({B, Sk, Hkv, D}, k_host, Device::Cuda);
    Tensor v = Tensor::from_host({B, Sk, Hkv, D}, v_host, Device::Cuda);
    Tensor out = flash_attention(q, k, v, causal);

    expect_near_vec(out.template to_host<T>(), expected,
                    attention_tolerances(DTypeTraits<T>::value));
}

TEST(FlashAttentionTest, Small) {
    run_flash_case<__half>(1, 16, 16, 4, 4, 64);
    run_flash_case<__nv_bfloat16>(1, 16, 16, 4, 4, 64, true, 3);
}

TEST(FlashAttentionTest, TileBoundary) {
    run_flash_case<__half>(1, 32, 32, 4, 4, 64);
    run_flash_case<__nv_bfloat16>(1, 32, 32, 4, 4, 64, true, 5);
    run_flash_case<__half>(1, 64, 64, 4, 4, 64, true, 11);
    run_flash_case<__nv_bfloat16>(1, 64, 64, 4, 4, 128, true, 13);
}

TEST(FlashAttentionTest, Unaligned) {
    run_flash_case<__half>(1, 33, 33, 4, 4, 128);
    run_flash_case<__nv_bfloat16>(1, 33, 33, 4, 4, 128, true, 7);
    // BQ=128 / BK=64 edges.
    for (int S : {31, 32, 33, 63, 64, 65, 127, 128, 129}) {
        run_flash_case<__half>(1, S, S, 4, 4, 64, true, 100 + S);
        run_flash_case<__nv_bfloat16>(1, S, S, 4, 4, 128, true, 200 + S);
    }
}

TEST(FlashAttentionTest, TinyLlamaLike) {
    run_flash_case<__half>(1, 128, 128, 32, 4, 64);
}

TEST(FlashAttentionTest, MistralLike) {
    run_flash_case<__nv_bfloat16>(1, 128, 128, 32, 8, 128);
}

TEST(FlashAttentionTest, ChunkedPrefill) {
    run_flash_case<__nv_bfloat16>(1, 64, 257, 32, 8, 128);
}

TEST(FlashAttentionTest, NonCausal) {
    run_flash_case<__half>(1, 64, 96, 4, 4, 64, /*causal=*/false);
}

TEST(FlashAttentionTest, BatchTwo) {
    run_flash_case<__half>(2, 48, 48, 4, 2, 64);
}

TEST(FlashAttentionErrorTest, UnsupportedDtype) {
    Tensor q({1, 16, 4, 64}, DType::FP32, Device::Cuda);
    Tensor k({1, 16, 4, 64}, DType::FP32, Device::Cuda);
    Tensor v({1, 16, 4, 64}, DType::FP32, Device::Cuda);
    EXPECT_THROW(flash_attention(q, k, v), std::invalid_argument);
}

TEST(FlashAttentionErrorTest, UnsupportedHeadDim) {
    Tensor q({1, 16, 4, 32}, DType::FP16, Device::Cuda);
    Tensor k({1, 16, 4, 32}, DType::FP16, Device::Cuda);
    Tensor v({1, 16, 4, 32}, DType::FP16, Device::Cuda);
    EXPECT_THROW(flash_attention(q, k, v), std::invalid_argument);
}

TEST(AttentionErrorTest, NonContiguous) {
    auto q = Tensor({1, 4, 8, 4}, DType::FP32, Device::Cuda).transpose(2, 3);
    Tensor k({1, 4, 4, 8}, DType::FP32, Device::Cuda);
    Tensor v({1, 4, 4, 8}, DType::FP32, Device::Cuda);
    ASSERT_FALSE(q.is_contiguous());
    EXPECT_THROW(attention(q, k, v), std::invalid_argument);
}
