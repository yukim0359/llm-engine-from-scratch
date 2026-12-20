#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "llm/ops/ops.hpp"

using namespace llm;

namespace {

constexpr int64_t kGroup = 128;
constexpr uint32_t kSignFlip = 0x88888888u;

void store_nibble(std::vector<int32_t>& words, size_t index, int lane, int nibble) {
    uint32_t word = static_cast<uint32_t>(words[index]);
    const unsigned shift = static_cast<unsigned>(4 * lane);
    word = (word & ~(0xfu << shift)) | ((static_cast<uint32_t>(nibble) & 0xfu) << shift);
    words[index] = static_cast<int32_t>(word);
}

struct GptqBuffers {
    int64_t batch = 1;
    int64_t out_features = 8;
    int64_t columns = 256;
    int stored_zero = 8;
    bool shared_g_idx = true;
    bool contiguous_groups = true;
    std::vector<int> codes;
    std::vector<float> logical_scales;
    Tensor qweight;
    Tensor qzeros;
    Tensor scales;
    Tensor g_idx;
};

GptqBuffers make_gptq(int64_t batch, int64_t out_features, int64_t columns, int stored_zero,
                      bool shared_g_idx, bool contiguous_groups) {
    EXPECT_EQ(columns % kGroup, 0);
    EXPECT_EQ(out_features % 8, 0);
    const int64_t packs = columns / 8;
    const int64_t groups = columns / kGroup;
    const int64_t zero_cols = out_features / 8;

    GptqBuffers layer;
    layer.batch = batch;
    layer.out_features = out_features;
    layer.columns = columns;
    layer.stored_zero = stored_zero;
    layer.shared_g_idx = shared_g_idx;
    layer.contiguous_groups = contiguous_groups;
    layer.codes.assign(static_cast<size_t>(batch * out_features * columns), 0);
    layer.logical_scales.assign(static_cast<size_t>(batch * groups * out_features), 0.f);

    std::vector<int32_t> qweight(static_cast<size_t>(batch * packs * out_features), 0);
    std::vector<int32_t> qzeros(static_cast<size_t>(batch * groups * zero_cols), 0);
    std::vector<__half> scales(static_cast<size_t>(batch * groups * out_features));
    const int64_t g_idx_batch = shared_g_idx ? 1 : batch;
    std::vector<int32_t> g_idx(static_cast<size_t>(g_idx_batch * columns), 0);

    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t n = 0; n < out_features; ++n) {
            for (int64_t c = 0; c < columns; ++c) {
                const int code = static_cast<int>((b + n + c) % 16);
                layer.codes[static_cast<size_t>((b * out_features + n) * columns + c)] = code;
                const size_t word = static_cast<size_t>((b * packs + c / 8) * out_features + n);
                store_nibble(qweight, word, static_cast<int>(c % 8), code);
            }
        }
        for (int64_t g = 0; g < groups; ++g) {
            for (int64_t n = 0; n < out_features; ++n) {
                const float scale = static_cast<float>((g + 1) * (n + 1) + b);
                layer.logical_scales[static_cast<size_t>((b * groups + g) * out_features + n)] =
                    scale;
                scales[static_cast<size_t>((b * groups + g) * out_features + n)] =
                    __float2half(scale);
                store_nibble(qzeros, static_cast<size_t>((b * groups + g) * zero_cols + n / 8),
                             static_cast<int>(n % 8), stored_zero);
            }
        }
    }
    for (int64_t b = 0; b < g_idx_batch; ++b) {
        for (int64_t c = 0; c < columns; ++c) {
            int32_t group = static_cast<int32_t>(c / kGroup);
            if (!contiguous_groups && c == 0) {
                group = 1;
            }
            g_idx[static_cast<size_t>(b * columns + c)] = group;
        }
    }

    std::vector<int64_t> weight_shape;
    std::vector<int64_t> zero_shape;
    std::vector<int64_t> scale_shape;
    if (batch != 1) {
        weight_shape.push_back(batch);
        zero_shape.push_back(batch);
        scale_shape.push_back(batch);
    }
    weight_shape.insert(weight_shape.end(), {packs, out_features});
    zero_shape.insert(zero_shape.end(), {groups, zero_cols});
    scale_shape.insert(scale_shape.end(), {groups, out_features});

    layer.qweight = Tensor::from_host(weight_shape, qweight, Device::Cuda);
    layer.qzeros = Tensor::from_host(zero_shape, qzeros, Device::Cuda);
    layer.scales = Tensor::from_host(scale_shape, scales, Device::Cuda);
    if (shared_g_idx) {
        layer.g_idx = Tensor::from_host({columns}, g_idx, Device::Cuda);
    } else if (batch > 1) {
        layer.g_idx = Tensor::from_host({batch, columns}, g_idx, Device::Cuda);
    } else {
        layer.g_idx = Tensor::from_host({columns}, g_idx, Device::Cuda);
    }
    return layer;
}

Int4Weight repack(const GptqBuffers& layer, GPTQFormat format) {
    return repack_gptq(layer.qweight, layer.qzeros, layer.scales, layer.g_idx, kGroup, format);
}

}  // namespace

TEST(GPTQRepackTest, TransposesAndFlipsSignBit) {
    const GptqBuffers layer = make_gptq(1, 8, 256, /*stored_zero=*/8, true, true);
    const Int4Weight weight = repack(layer, GPTQFormat::V2);

    const int64_t packs = layer.columns / 8;
    const int64_t groups = layer.columns / kGroup;
    ASSERT_EQ(weight.group_size, kGroup);
    ASSERT_EQ(weight.packed.shape(), (std::vector<int64_t>{layer.out_features, packs}));
    ASSERT_EQ(weight.scales.shape(), (std::vector<int64_t>{layer.out_features, groups}));
    ASSERT_EQ(weight.packed.dtype(), DType::INT32);
    ASSERT_EQ(weight.scales.dtype(), DType::FP16);

    const auto packed = weight.packed.to_host<int32_t>();
    const auto qweight = layer.qweight.to_host<int32_t>();
    for (int64_t n = 0; n < layer.out_features; ++n) {
        for (int64_t p = 0; p < packs; ++p) {
            const uint32_t source =
                static_cast<uint32_t>(qweight[static_cast<size_t>(p * layer.out_features + n)]);
            const uint32_t actual =
                static_cast<uint32_t>(packed[static_cast<size_t>(n * packs + p)]);
            EXPECT_EQ(actual, source ^ kSignFlip) << "n=" << n << " p=" << p;
        }
    }

    const auto scales = weight.scales.to_host<__half>();
    const auto gptq_scales = layer.scales.to_host<__half>();
    for (int64_t n = 0; n < layer.out_features; ++n) {
        for (int64_t g = 0; g < groups; ++g) {
            EXPECT_EQ(scales[static_cast<size_t>(n * groups + g)],
                      gptq_scales[static_cast<size_t>(g * layer.out_features + n)]);
        }
    }
}

TEST(GPTQRepackTest, V1AndV2SymmetricZerosMatch) {
    const GptqBuffers v1 = make_gptq(1, 8, 256, /*stored_zero=*/7, true, true);
    const GptqBuffers v2 = make_gptq(1, 8, 256, /*stored_zero=*/8, true, true);
    const auto packed_v1 = repack(v1, GPTQFormat::V1).packed.to_host<int32_t>();
    const auto packed_v2 = repack(v2, GPTQFormat::V2).packed.to_host<int32_t>();
    EXPECT_EQ(packed_v1, packed_v2);

    for (GPTQFormat format : {GPTQFormat::V1, GPTQFormat::V2}) {
        const GptqBuffers& layer = format == GPTQFormat::V1 ? v1 : v2;
        const Tensor dense = dequantize_int4(repack(layer, format), DType::FP32);
        const auto actual = dense.to_host<float>();
        for (int64_t n = 0; n < layer.out_features; ++n) {
            for (int64_t c = 0; c < layer.columns; ++c) {
                const int64_t g = c / kGroup;
                const int code = layer.codes[static_cast<size_t>(n * layer.columns + c)];
                const float scale =
                    layer.logical_scales[static_cast<size_t>(g * layer.out_features + n)];
                EXPECT_FLOAT_EQ(actual[static_cast<size_t>(n * layer.columns + c)],
                                scale * (code - 8))
                    << "format=" << static_cast<int>(format) << " n=" << n << " c=" << c;
            }
        }
    }
}

TEST(GPTQRepackTest, RejectsWrongZeroPoint) {
    const GptqBuffers stored_eight = make_gptq(1, 8, 128, /*stored_zero=*/8, true, true);
    EXPECT_THROW(repack(stored_eight, GPTQFormat::V1), std::invalid_argument);

    const GptqBuffers stored_seven = make_gptq(1, 8, 128, /*stored_zero=*/7, true, true);
    EXPECT_THROW(repack(stored_seven, GPTQFormat::V2), std::invalid_argument);
}

TEST(GPTQRepackTest, RejectsActOrder) {
    const GptqBuffers layer = make_gptq(1, 8, 128, /*stored_zero=*/8, true, false);
    EXPECT_THROW(repack(layer, GPTQFormat::V2), std::invalid_argument);
}

TEST(GPTQRepackTest, LeadingDimension) {
    const GptqBuffers layer = make_gptq(2, 8, 128, /*stored_zero=*/8, false, true);
    const Int4Weight weight = repack(layer, GPTQFormat::V2);
    ASSERT_EQ(weight.packed.shape(), (std::vector<int64_t>{2, 8, 16}));
    ASSERT_EQ(weight.scales.shape(), (std::vector<int64_t>{2, 8, 1}));

    const auto packed = weight.packed.to_host<int32_t>();
    const auto qweight = layer.qweight.to_host<int32_t>();
    constexpr int64_t kPacks = 16;
    constexpr int64_t kN = 8;
    for (int64_t b = 0; b < 2; ++b) {
        for (int64_t n = 0; n < kN; ++n) {
            for (int64_t p = 0; p < kPacks; ++p) {
                const uint32_t source =
                    static_cast<uint32_t>(qweight[static_cast<size_t>((b * kPacks + p) * kN + n)]);
                const uint32_t actual =
                    static_cast<uint32_t>(packed[static_cast<size_t>((b * kN + n) * kPacks + p)]);
                EXPECT_EQ(actual, source ^ kSignFlip);
            }
        }
    }
}

TEST(GPTQRepackTest, ExpertsAndGroups) {
    const GptqBuffers layer = make_gptq(2, 8, 256, /*stored_zero=*/8, false, true);
    const Int4Weight weight = repack(layer, GPTQFormat::V2);
    ASSERT_EQ(weight.packed.shape(), (std::vector<int64_t>{2, 8, 32}));
    ASSERT_EQ(weight.scales.shape(), (std::vector<int64_t>{2, 8, 2}));

    const auto packed = weight.packed.to_host<int32_t>();
    const auto qweight = layer.qweight.to_host<int32_t>();
    constexpr int64_t kPacks = 32;
    constexpr int64_t kN = 8;
    for (int64_t b = 0; b < 2; ++b) {
        for (int64_t n = 0; n < kN; ++n) {
            for (int64_t p = 0; p < kPacks; ++p) {
                const uint32_t source =
                    static_cast<uint32_t>(qweight[static_cast<size_t>((b * kPacks + p) * kN + n)]);
                const uint32_t actual =
                    static_cast<uint32_t>(packed[static_cast<size_t>((b * kN + n) * kPacks + p)]);
                EXPECT_EQ(actual, source ^ kSignFlip);
            }
        }
    }

    const auto scales = weight.scales.to_host<__half>();
    const auto gptq_scales = layer.scales.to_host<__half>();
    constexpr int64_t kGroups = 2;
    for (int64_t b = 0; b < 2; ++b) {
        for (int64_t n = 0; n < kN; ++n) {
            for (int64_t g = 0; g < kGroups; ++g) {
                EXPECT_EQ(scales[static_cast<size_t>((b * kN + n) * kGroups + g)],
                          gptq_scales[static_cast<size_t>((b * kGroups + g) * kN + n)]);
            }
        }
    }
}

TEST(GPTQRepackTest, EmptyLeadingDimension) {
    const GptqBuffers layer = make_gptq(0, 8, 128, /*stored_zero=*/8, true, true);
    const Int4Weight weight = repack(layer, GPTQFormat::V2);
    EXPECT_EQ(weight.packed.shape(), (std::vector<int64_t>{0, 8, 16}));
    EXPECT_EQ(weight.scales.shape(), (std::vector<int64_t>{0, 8, 1}));
    EXPECT_EQ(weight.packed.numel(), 0u);
    EXPECT_EQ(weight.scales.numel(), 0u);
}

TEST(GPTQRepackTest, RejectsUnsupportedGroupSize) {
    const GptqBuffers layer = make_gptq(1, 8, 128, /*stored_zero=*/8, true, true);
    EXPECT_THROW(
        repack_gptq(layer.qweight, layer.qzeros, layer.scales, layer.g_idx, 64, GPTQFormat::V2),
        std::invalid_argument);
}
