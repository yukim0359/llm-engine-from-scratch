#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <random>
#include <vector>

#include "llm/model/model.hpp"
#include "llm/model/model_checks.hpp"
#include "llm/model/weight_utils.hpp"
#include "llm/ops/ops.hpp"
#include "test_model_utils.hpp"
#include "test_utils.hpp"

namespace {

template <typename Scale = __half>
Int4Weight make_int4(int64_t rows, int64_t cols, uint32_t seed) {
    EXPECT_EQ(cols % 128, 0);
    const int64_t packs = cols / 8;
    const int64_t groups = cols / 128;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> nibble(0, 15);
    std::uniform_real_distribution<float> scale_dist(0.5f, 1.5f);

    std::vector<int32_t> packed(static_cast<size_t>(rows * packs));
    for (int32_t& word : packed) {
        uint32_t bits = 0;
        for (int lane = 0; lane < 8; ++lane) {
            bits |= (static_cast<uint32_t>(nibble(rng)) & 0xfu) << static_cast<unsigned>(4 * lane);
        }
        word = static_cast<int32_t>(bits);
    }
    std::vector<Scale> scales(static_cast<size_t>(rows * groups));
    for (Scale& scale : scales) {
        scale = from_f32<Scale>(scale_dist(rng));
    }

    Int4Weight weight;
    weight.packed = Tensor::from_host({rows, packs}, packed, Device::Cuda);
    weight.scales = Tensor::from_host({rows, groups}, scales, Device::Cuda);
    weight.group_size = 128;
    return weight;
}

template <typename T>
void expect_same(const Tensor& actual, const Tensor& expected) {
    ASSERT_EQ(actual.shape(), expected.shape());
    ASSERT_EQ(actual.dtype(), expected.dtype());
    const auto a = actual.to_host<T>();
    const auto e = expected.to_host<T>();
    ASSERT_EQ(a.size(), e.size());
    const Tolerance tol = tolerances(actual.dtype());
    for (size_t i = 0; i < a.size(); ++i) {
        const float ref = to_f32(e[i]);
        EXPECT_NEAR(to_f32(a[i]), ref, tol.atol + tol.rtol * std::abs(ref)) << "index = " << i;
    }
}

template <typename T>
void expect_int4_linear(const Tensor& x, const Int4Weight& weight, const Tensor* bias = nullptr) {
    const Tensor dense = dequantize_int4(weight, x.dtype());
    expect_same<T>(linear(x, weight, bias), linear(x, dense, bias));
}

int host_unpack_int4(uint32_t packed, int lane) {
    const int q = static_cast<int>((packed >> static_cast<unsigned>(4 * lane)) & 0xfu);
    return q >= 8 ? q - 16 : q;
}

// GEMV applies the group scale after the integer dot product.
template <typename T, typename Scale>
void expect_int4_gemv(const Tensor& x, const Int4Weight& weight, const Tensor* bias = nullptr) {
    const Tensor actual = linear(x, weight, bias);
    const int64_t N = weight.packed.size(0);
    const int64_t packs = weight.packed.size(1);
    const int64_t groups = packs / 16;
    const int64_t K = packs * 8;
    const auto xv = x.to_host<T>();
    const auto words = weight.packed.to_host<int32_t>();
    const auto scales = weight.scales.to_host<Scale>();
    ASSERT_EQ(actual.numel(), static_cast<size_t>(N));
    ASSERT_EQ(xv.size() % static_cast<size_t>(K), 0u);
    const T* row = xv.data() + xv.size() - static_cast<size_t>(K);
    std::vector<T> bias_h;
    if (bias != nullptr) {
        bias_h = bias->to_host<T>();
    }

    const auto got = actual.to_host<T>();
    const Tolerance tol = tolerances(actual.dtype());
    for (int64_t n = 0; n < N; ++n) {
        float acc = 0.f;
        for (int64_t p = 0; p < packs; ++p) {
            const uint32_t word = static_cast<uint32_t>(words[static_cast<size_t>(n * packs + p)]);
            const float scale = to_f32(scales[static_cast<size_t>(n * groups + p / 16)]);
            float partial = 0.f;
            for (int i = 0; i < 8; ++i) {
                partial += static_cast<float>(host_unpack_int4(word, i)) *
                           to_f32(row[static_cast<size_t>(p * 8 + i)]);
            }
            acc += scale * partial;
        }
        if (bias != nullptr) {
            acc += to_f32(bias_h[static_cast<size_t>(n)]);
        }
        const float ref = to_f32(from_f32<T>(acc));
        EXPECT_NEAR(to_f32(got[static_cast<size_t>(n)]), ref, tol.atol + tol.rtol * std::abs(ref))
            << "row = " << n;
    }
}

}  // namespace

TEST(LinearWeightTest, Dense) {
    constexpr int64_t M = 3;
    constexpr int64_t N = 4;
    constexpr int64_t K = 5;
    Tensor x = rand_weight<float>({M, K}, 1);
    Tensor w = rand_weight<float>({N, K}, 2);
    Tensor bias = rand_weight<float>({N}, 3);
    const LinearWeight wrapped = w;

    expect_same<float>(linear(x, wrapped, &bias), linear(x, w, &bias));
}

TEST(LinearWeightTest, Int4) {
    constexpr int64_t M = 2;
    constexpr int64_t N = 4;
    constexpr int64_t K = 128;
    Tensor x = rand_weight<float>({M, K}, 4);
    Tensor bias = rand_weight<float>({N}, 5);
    const Int4Weight weight = make_int4(N, K, 6);
    const Tensor dense = dequantize_int4(weight, DType::FP32);
    const LinearWeight wrapped = weight;

    const Tensor expected = linear(x, dense, &bias);
    expect_same<float>(linear(x, weight, &bias), expected);
    expect_same<float>(linear(x, wrapped, &bias), expected);
}

TEST(LinearWeightTest, Int4BF16) {
    constexpr int64_t M = 2;
    constexpr int64_t N = 3;
    constexpr int64_t K = 128;
    Tensor x = rand_weight<__nv_bfloat16>({M, K}, 7);
    const Int4Weight weight = make_int4(N, K, 8);
    const Tensor dense = dequantize_int4(weight, DType::BF16);

    expect_same<__nv_bfloat16>(linear(x, weight), linear(x, dense));
}

TEST(LinearWeightTest, Int4GemvFp16) {
    Tensor x = rand_weight<__half>({1, 128}, 30);
    expect_int4_gemv<__half, __half>(x, make_int4(8, 128, 31));
}

TEST(LinearWeightTest, Int4GemvBf16) {
    Tensor x = rand_weight<__nv_bfloat16>({1, 128}, 32);
    expect_int4_gemv<__nv_bfloat16, __nv_bfloat16>(x, make_int4<__nv_bfloat16>(8, 128, 33));
}

TEST(LinearWeightTest, Int4GemvFp16ScaleBf16Activation) {
    Tensor x = rand_weight<__nv_bfloat16>({1, 128}, 34);
    expect_int4_gemv<__nv_bfloat16, __half>(x, make_int4<__half>(8, 128, 35));
}

TEST(LinearWeightTest, Int4GemvMultipleGroups) {
    constexpr int64_t K = 384;
    Tensor x = rand_weight<__half>({1, K}, 36);
    expect_int4_gemv<__half, __half>(x, make_int4(4, K, 37));
}

TEST(LinearWeightTest, Int4GemvPartialBlock) {
    Tensor x = rand_weight<__half>({1, 128}, 38);
    expect_int4_gemv<__half, __half>(x, make_int4(9, 128, 39));
}

TEST(LinearWeightTest, Int4GemvBias) {
    Tensor x = rand_weight<__half>({1, 128}, 40);
    Tensor bias = rand_weight<__half>({8}, 41);
    expect_int4_gemv<__half, __half>(x, make_int4(8, 128, 42), &bias);
}

TEST(LinearWeightTest, Int4GemvRank3) {
    Tensor x = rand_weight<__half>({1, 1, 128}, 43);
    expect_int4_gemv<__half, __half>(x, make_int4(8, 128, 44));
}

TEST(LinearWeightTest, Int4GemvDecodesEveryCodeInOrder) {
    constexpr int64_t K = 128;
    std::vector<int32_t> packed(K / 8, 0);
    uint32_t low = 0;
    uint32_t high = 0;
    for (int lane = 0; lane < 8; ++lane) {
        low |= static_cast<uint32_t>(lane) << (4 * lane);
        high |= static_cast<uint32_t>(8 + lane) << (4 * lane);
    }
    packed[0] = static_cast<int32_t>(low);
    packed[1] = static_cast<int32_t>(high);

    Int4Weight weight;
    weight.packed = Tensor::from_host({1, K / 8}, packed, Device::Cuda);
    weight.scales =
        Tensor::from_host({1, 1}, std::vector<__half>{from_f32<__half>(1.f)}, Device::Cuda);
    weight.group_size = 128;

    std::vector<__half> x_fp16(K, from_f32<__half>(0.f));
    std::vector<__nv_bfloat16> x_bf16(K, from_f32<__nv_bfloat16>(0.f));
    for (int i = 0; i < 16; ++i) {
        x_fp16[static_cast<size_t>(i)] = from_f32<__half>(static_cast<float>(i + 1));
        x_bf16[static_cast<size_t>(i)] = from_f32<__nv_bfloat16>(static_cast<float>(i + 1));
    }
    expect_int4_gemv<__half, __half>(Tensor::from_host({1, K}, x_fp16, Device::Cuda), weight);
    expect_int4_gemv<__nv_bfloat16, __half>(Tensor::from_host({1, K}, x_bf16, Device::Cuda),
                                            weight);
}

TEST(LinearWeightTest, Int4FallsBackWhenMGreaterThanOne) {
    Tensor prefill = rand_weight<__half>({1, 4, 128}, 45);
    expect_int4_linear<__half>(prefill, make_int4(8, 128, 46));
    Tensor batched = rand_weight<__half>({8, 1, 128}, 47);
    expect_int4_linear<__half>(batched, make_int4(8, 128, 48));
}

TEST(LinearWeightTest, WrongShape) {
    Int4Weight weight = make_int4(4, 128, 9);
    weight.packed = Tensor::from_host({4, 15}, std::vector<int32_t>(4 * 15, 0), Device::Cuda);
    EXPECT_THROW(require_linear_weight(weight, "qkv_proj", 4, 128, DType::FP32),
                 std::invalid_argument);

    weight = make_int4(4, 128, 11);
    weight.group_size = 64;
    EXPECT_THROW(require_linear_weight(weight, "qkv_proj", 4, 128, DType::FP32),
                 std::invalid_argument);
}

TEST(ConcatLinearRowsTest, Dense) {
    Tensor a = rand_weight<float>({2, 3}, 12);
    Tensor b = rand_weight<float>({1, 3}, 13);
    const Tensor expected = concat_rows({a, b});
    const LinearWeight out = concat_linear_rows({LinearWeight{a}, LinearWeight{b}});
    EXPECT_EQ(std::get<Tensor>(out).to_host<float>(), expected.to_host<float>());
}

TEST(ConcatLinearRowsTest, Int4) {
    const Int4Weight a = make_int4(2, 128, 14);
    const Int4Weight b = make_int4(3, 128, 15);
    const LinearWeight fused = concat_linear_rows({a, b});
    const Int4Weight& out = std::get<Int4Weight>(fused);

    const Tensor separate =
        concat_rows({dequantize_int4(a, DType::FP32), dequantize_int4(b, DType::FP32)});
    expect_same<float>(dequantize_int4(out, DType::FP32), separate);
    EXPECT_EQ(out.group_size, 128);
}

TEST(ConcatLinearRowsTest, RejectsInconsistentParts) {
    Int4Weight a = make_int4(8, 128, 18);
    Int4Weight b = make_int4(4, 128, 19);
    a.scales = make_int4(4, 128, 20).scales;
    b.scales = make_int4(8, 128, 21).scales;
    EXPECT_THROW(concat_linear_rows({a, b}), std::invalid_argument);
}

TEST(ConcatLinearRowsTest, RejectsMixedKinds) {
    Tensor dense = rand_weight<float>({2, 128}, 16);
    const Int4Weight quantized = make_int4(2, 128, 17);
    EXPECT_THROW(concat_linear_rows({dense, quantized}), std::invalid_argument);
}

TEST(ModelTest, Int4Weights) {
    ModelConfig cfg = tiny_config(/*layers=*/1);
    cfg.hidden_size = 128;
    cfg.intermediate_size = 128;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;

    const int64_t C = cfg.hidden_size;
    const int64_t I = cfg.intermediate_size;
    const int64_t Q = cfg.num_attention_heads * cfg.head_dim;
    const int64_t KV = cfg.num_key_value_heads * cfg.head_dim;
    const int64_t V = cfg.vocab_size;

    TransformerBlockWeights quantized_block;
    quantized_block.input_layernorm = rand_weight<float>({C}, 20);
    quantized_block.post_attention_layernorm = rand_weight<float>({C}, 21);
    quantized_block.attention.qkv_proj = make_int4(Q + 2 * KV, C, 22);
    quantized_block.attention.o_proj = make_int4(C, Q, 23);
    MLPWeights quantized_mlp;
    quantized_mlp.gate_up_proj = make_int4(2 * I, C, 24);
    quantized_mlp.down_proj = make_int4(C, I, 25);
    quantized_block.mlp = quantized_mlp;
    const Int4Weight quantized_head = make_int4(V, C, 26);

    TransformerBlockWeights dense_block;
    dense_block.input_layernorm = quantized_block.input_layernorm;
    dense_block.post_attention_layernorm = quantized_block.post_attention_layernorm;
    dense_block.attention.qkv_proj =
        dequantize_int4(std::get<Int4Weight>(quantized_block.attention.qkv_proj), DType::FP32);
    dense_block.attention.o_proj =
        dequantize_int4(std::get<Int4Weight>(quantized_block.attention.o_proj), DType::FP32);
    MLPWeights dense_mlp;
    dense_mlp.gate_up_proj =
        dequantize_int4(std::get<Int4Weight>(quantized_mlp.gate_up_proj), DType::FP32);
    dense_mlp.down_proj =
        dequantize_int4(std::get<Int4Weight>(quantized_mlp.down_proj), DType::FP32);
    dense_block.mlp = dense_mlp;

    Tensor embed = rand_weight<float>({V, C}, 27);
    Tensor norm = rand_weight<float>({C}, 28);
    Model quantized(cfg, embed, {quantized_block}, norm, quantized_head);
    Model dense(cfg, embed, {dense_block}, norm, dequantize_int4(quantized_head, DType::FP32));

    auto ids = Tensor::from_host({1, 2}, std::vector<int32_t>{1, 3}, Device::Cuda);
    auto pos = Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda);
    expect_same<float>(quantized.forward(ids, pos), dense.forward(ids, pos));
}
