#include <cuda_bf16.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

uint32_t repeated_nibble(int nibble) {
    uint32_t word = 0;
    for (int lane = 0; lane < 8; ++lane) {
        word |= (static_cast<uint32_t>(nibble) & 0xfu) << static_cast<unsigned>(4 * lane);
    }
    return word;
}

Int4Weight make_weight(const std::vector<int64_t>& packed_shape, const std::vector<int32_t>& packed,
                       const std::vector<int64_t>& scale_shape, const std::vector<float>& scales) {
    std::vector<__half> half_scales(scales.size());
    for (size_t i = 0; i < scales.size(); ++i) {
        half_scales[i] = from_f32<__half>(scales[i]);
    }
    Int4Weight weight;
    weight.packed = Tensor::from_host(packed_shape, packed, Device::Cuda);
    weight.scales = Tensor::from_host(scale_shape, half_scales, Device::Cuda);
    weight.group_size = 128;
    return weight;
}

}  // namespace

TEST(DequantizeInt4Test, SignedNibblesAndGroups) {
    constexpr int64_t kN = 2;
    constexpr int64_t kPacks = 32;
    constexpr int64_t kGroups = 2;
    std::vector<int32_t> packed(static_cast<size_t>(kN * kPacks));
    std::vector<float> scales = {1.f, 2.f, 3.f, 4.f};
    const int nibbles[2][2] = {{8, 7}, {0, 15}};
    const float signed_q[2][2] = {{-8.f, 7.f}, {0.f, -1.f}};
    for (int64_t n = 0; n < kN; ++n) {
        for (int64_t p = 0; p < kPacks; ++p) {
            const int group = p < 16 ? 0 : 1;
            packed[static_cast<size_t>(n * kPacks + p)] =
                static_cast<int32_t>(repeated_nibble(nibbles[n][group]));
        }
    }

    const Int4Weight weight = make_weight({kN, kPacks}, packed, {kN, kGroups}, scales);
    const Tensor out = dequantize_int4(weight, DType::FP32);
    ASSERT_EQ(out.shape(), (std::vector<int64_t>{kN, 256}));

    const auto actual = out.to_host<float>();
    for (int64_t n = 0; n < kN; ++n) {
        for (int64_t c = 0; c < 256; ++c) {
            const float scale = scales[static_cast<size_t>(n * kGroups + c / 128)];
            EXPECT_FLOAT_EQ(actual[static_cast<size_t>(n * 256 + c)], scale * signed_q[n][c / 128]);
        }
    }
}

TEST(DequantizeInt4Test, BFloat16) {
    const std::vector<int32_t> packed(16, static_cast<int32_t>(repeated_nibble(8)));
    const std::vector<__nv_bfloat16> scales = {__float2bfloat16(1.5f)};
    Int4Weight weight;
    weight.packed = Tensor::from_host({1, 16}, packed, Device::Cuda);
    weight.scales = Tensor::from_host({1, 1}, scales, Device::Cuda);
    weight.group_size = 128;

    const Tensor out = dequantize_int4(weight, DType::BF16);
    ASSERT_EQ(out.dtype(), DType::BF16);
    const auto actual = out.to_host<__nv_bfloat16>();
    ASSERT_EQ(actual.size(), 128u);
    for (const __nv_bfloat16 value : actual) {
        EXPECT_FLOAT_EQ(to_f32(value), -12.f);
    }
}

TEST(DequantizeInt4Test, LeadingDimension) {
    std::vector<int32_t> packed(2 * 16, static_cast<int32_t>(repeated_nibble(9)));
    const std::vector<float> scales = {0.5f, -0.25f};
    const Int4Weight weight = make_weight({2, 1, 16}, packed, {2, 1, 1}, scales);
    const Tensor out = dequantize_int4(weight, DType::FP32);
    ASSERT_EQ(out.shape(), (std::vector<int64_t>{2, 1, 128}));
    const auto actual = out.to_host<float>();
    for (int64_t b = 0; b < 2; ++b) {
        for (int64_t c = 0; c < 128; ++c) {
            EXPECT_FLOAT_EQ(actual[static_cast<size_t>(b * 128 + c)],
                            scales[static_cast<size_t>(b)] * -7.f);
        }
    }
}

TEST(DequantizeInt4Test, LaneSigns) {
    std::vector<int32_t> packed(16, 0);
    uint32_t word = 0;
    word |= 0x8u;
    word |= 0xfu << 4;
    word |= 0x7u << 8;
    packed[0] = static_cast<int32_t>(word);

    const Int4Weight weight = make_weight({1, 16}, packed, {1, 1}, {1.f});
    const Tensor out = dequantize_int4(weight, DType::FP32);
    const auto actual = out.to_host<float>();
    ASSERT_EQ(actual.size(), 128u);
    EXPECT_FLOAT_EQ(actual[0], -8.f);
    EXPECT_FLOAT_EQ(actual[1], -1.f);
    EXPECT_FLOAT_EQ(actual[2], 7.f);
    for (size_t i = 3; i < actual.size(); ++i) {
        EXPECT_FLOAT_EQ(actual[i], 0.f);
    }
}

TEST(DequantizeInt4Test, Float16) {
    const std::vector<int32_t> packed(16, static_cast<int32_t>(repeated_nibble(8)));
    const Int4Weight weight = make_weight({1, 16}, packed, {1, 1}, {1.5f});
    const Tensor out = dequantize_int4(weight, DType::FP16);
    ASSERT_EQ(out.dtype(), DType::FP16);
    const auto actual = out.to_host<__half>();
    ASSERT_EQ(actual.size(), 128u);
    for (const __half value : actual) {
        EXPECT_FLOAT_EQ(to_f32(value), -12.f);
    }
}

TEST(DequantizeInt4Test, ExpertBatch) {
    constexpr int64_t kE = 2;
    constexpr int64_t kN = 2;
    constexpr int64_t kPacks = 16;
    std::vector<int32_t> packed(static_cast<size_t>(kE * kN * kPacks),
                                static_cast<int32_t>(repeated_nibble(7)));
    const std::vector<float> scales = {1.f, 2.f, -0.5f, 4.f};
    const Int4Weight weight = make_weight({kE, kN, kPacks}, packed, {kE, kN, 1}, scales);
    const Tensor out = dequantize_int4(weight, DType::FP32);
    ASSERT_EQ(out.shape(), (std::vector<int64_t>{kE, kN, 128}));
    const auto actual = out.to_host<float>();
    for (int64_t e = 0; e < kE; ++e) {
        for (int64_t n = 0; n < kN; ++n) {
            const float scale = scales[static_cast<size_t>(e * kN + n)];
            for (int64_t c = 0; c < 128; ++c) {
                EXPECT_FLOAT_EQ(actual[static_cast<size_t>((e * kN + n) * 128 + c)], scale * 7.f);
            }
        }
    }
}

TEST(DequantizeInt4Test, EmptyLeadingDimension) {
    const Int4Weight weight = make_weight({0, 2, 16}, {}, {0, 2, 1}, {});
    const Tensor out = dequantize_int4(weight, DType::FP16);
    EXPECT_EQ(out.shape(), (std::vector<int64_t>{0, 2, 128}));
    EXPECT_EQ(out.dtype(), DType::FP16);
    EXPECT_EQ(out.numel(), 0u);
}

TEST(DequantizeInt4Test, RejectsFp32Scales) {
    Int4Weight weight;
    weight.packed = Tensor::from_host({1, 16}, std::vector<int32_t>(16, 0), Device::Cuda);
    weight.scales = Tensor::from_host({1, 1}, std::vector<float>{1.f}, Device::Cuda);
    weight.group_size = 128;
    EXPECT_THROW(dequantize_int4(weight, DType::FP32), std::invalid_argument);
}

TEST(DequantizeInt4Test, RejectsWrongGroupSize) {
    Int4Weight weight = make_weight({1, 16}, std::vector<int32_t>(16, 0), {1, 1}, {1.f});
    weight.group_size = 64;
    EXPECT_THROW(dequantize_int4(weight, DType::FP32), std::invalid_argument);
}
